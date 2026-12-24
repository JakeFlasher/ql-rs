use ql_ad::Real;
use ql_math::ou_moments::{decay_moment2, decay_ratio, integrated_decay_square};
use ql_math::{checked_small_solve, norm_cdf, solve_tridiagonal};
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AdiScheme {
    Douglas,
    CraigSneyd,
    ModifiedCraigSneyd,
    HundsdorferVerwer,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Fd2dHestonEngine {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub theta: f64,
    pub scheme: AdiScheme,
}

impl Default for Fd2dHestonEngine {
    fn default() -> Self {
        Self {
            nx: 80,
            nv: 40,
            nt: 60,
            theta: 0.5,
            scheme: AdiScheme::ModifiedCraigSneyd,
        }
    }
}

fn barrier_eps(b: f64) -> f64 {
    1e-12 * b.abs().max(1.0)
}

struct AdiScratch<T: Real> {
    old: Vec<T>,
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    y0: Vec<T>,
    rhs1: Vec<T>,
    y1: Vec<T>,
    rhs2: Vec<T>,
    y2: Vec<T>,
    a0_y2: Vec<T>,
    a1_y2: Vec<T>,
    a2_y2: Vec<T>,
    r1: Vec<T>,
    r2: Vec<T>,
    x_lo: Vec<T>,
    x_di: Vec<T>,
    x_up: Vec<T>,
    x_b: Vec<T>,
    x_sol: Vec<T>,
    x_tri: Vec<T>,
    v_lo: Vec<T>,
    v_di: Vec<T>,
    v_up: Vec<T>,
    v_tri: Vec<T>,
}

impl<T: Real> AdiScratch<T> {
    fn new(nx: usize, nv: usize) -> Self {
        let n = nx * nv;
        Self {
            old: vec![T::zero(); n],
            a0: vec![T::zero(); n],
            a1: vec![T::zero(); n],
            a2: vec![T::zero(); n],
            y0: vec![T::zero(); n],
            rhs1: vec![T::zero(); n],
            y1: vec![T::zero(); n],
            rhs2: vec![T::zero(); n],
            y2: vec![T::zero(); n],
            a0_y2: vec![T::zero(); n],
            a1_y2: vec![T::zero(); n],
            a2_y2: vec![T::zero(); n],
            r1: vec![T::zero(); n],
            r2: vec![T::zero(); n],
            x_lo: vec![T::zero(); n],
            x_di: vec![T::zero(); n],
            x_up: vec![T::zero(); n],
            x_b: vec![T::zero(); nx],
            x_sol: vec![T::zero(); nx],
            x_tri: vec![T::zero(); n],
            v_lo: vec![T::zero(); nv],
            v_di: vec![T::zero(); nv],
            v_up: vec![T::zero(); nv],
            v_tri: vec![T::zero(); nv],
        }
    }
}

struct XSweepBuffers<'a, T> {
    out: &'a mut [T],
    lower: &'a mut [T],
    diagonal: &'a mut [T],
    upper: &'a mut [T],
    rhs: &'a mut [T],
    solution: &'a mut [T],
    factors: &'a mut [T],
    reuse: bool,
}
struct VSweepBuffers<'a, T> {
    out: &'a mut [T],
    lower: &'a mut [T],
    diagonal: &'a mut [T],
    upper: &'a mut [T],
    factors: &'a mut [T],
}

impl Fd2dHestonEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price_european<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        self.solve(
            p,
            (spot, strike),
            (None, None, T::zero()),
            (rate, div, expiry),
            (is_call, false),
            (None, None, None),
        )
    }

    fn price_european_with_theta<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
        theta: T,
    ) -> T {
        let (spot, strike, rate, div, expiry) = market;

        self.solve(
            p,
            (spot, strike),
            (None, None, T::zero()),
            (rate, div, expiry),
            (is_call, false),
            (None, None, Some(theta)),
        )
    }

    fn price_american_with_theta<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
        theta: T,
    ) -> T {
        let (spot, strike, rate, div, expiry) = market;

        self.solve(
            p,
            (spot, strike),
            (None, None, T::zero()),
            (rate, div, expiry),
            (is_call, true),
            (None, None, Some(theta)),
        )
    }

    fn price_knockout_rebate<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        barriers: (Option<f64>, Option<f64>, T),
        market: (T, T, T),
    ) -> T {
        let (lower_barrier, upper_barrier, rebate) = barriers;
        let (rate, div, expiry) = market;

        self.solve(
            p,
            (spot, T::zero()),
            (lower_barrier, upper_barrier, T::zero()),
            (rate, div, expiry),
            (true, false),
            (
                Some(rebate),
                lower_barrier.or(upper_barrier).map(f64::ln),
                None,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_american<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        self.solve(
            p,
            (spot, strike),
            (None, None, T::zero()),
            (rate, div, expiry),
            (is_call, true),
            (None, None, None),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_knockout_barrier<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        strike: T,
        lower_barrier: Option<f64>,
        upper_barrier: Option<f64>,
        rebate: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        if lower_barrier.is_some_and(|b| spot.val() <= b + barrier_eps(b))
            || upper_barrier.is_some_and(|b| spot.val() >= b - barrier_eps(b))
        {
            return rebate;
        }
        self.solve(
            p,
            (spot, strike),
            (lower_barrier, upper_barrier, rebate),
            (rate, div, expiry),
            (is_call, false),
            (None, lower_barrier.or(upper_barrier).map(f64::ln), None),
        )
    }

    /// Price a barrier option using the same ADI grid as the vanilla engine.
    /// Knock-in contracts are evaluated through in/out parity, so the method
    /// is consistent with the 1-D instrument API while retaining `T` AD
    /// sensitivities in the final interpolation.
    pub fn price_barrier<T: Real>(
        &self,
        p: &HestonParams<T>,
        option: &ql_instruments::BarrierOption,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
    ) -> T {
        let eps = barrier_eps(option.barrier);
        let breached = match option.barrier_type {
            ql_instruments::BarrierType::UpAndOut | ql_instruments::BarrierType::UpAndIn => {
                spot.val() >= option.barrier - eps
            }
            ql_instruments::BarrierType::DownAndOut | ql_instruments::BarrierType::DownAndIn => {
                spot.val() <= option.barrier + eps
            }
        };
        if breached {
            return match option.barrier_type {
                ql_instruments::BarrierType::UpAndOut | ql_instruments::BarrierType::DownAndOut => {
                    T::from_f64(option.rebate)
                }
                ql_instruments::BarrierType::UpAndIn | ql_instruments::BarrierType::DownAndIn => {
                    self.price_european(
                        p,
                        spot,
                        T::from_f64(option.strike),
                        rate,
                        div,
                        expiry,
                        option.option_type.is_call(),
                    )
                }
            };
        }
        let (lower, upper) = match option.barrier_type {
            ql_instruments::BarrierType::UpAndOut | ql_instruments::BarrierType::UpAndIn => {
                (None, Some(option.barrier))
            }
            ql_instruments::BarrierType::DownAndOut | ql_instruments::BarrierType::DownAndIn => {
                (Some(option.barrier), None)
            }
        };
        match option.barrier_type {
            ql_instruments::BarrierType::UpAndIn | ql_instruments::BarrierType::DownAndIn => {
                let vanilla = self.solve(
                    p,
                    (spot, T::from_f64(option.strike)),
                    (None, None, T::zero()),
                    (rate, div, expiry),
                    (option.option_type.is_call(), false),
                    (None, Some(option.barrier.ln()), None),
                );
                let out_no_rebate = self.price_knockout_barrier(
                    p,
                    spot,
                    T::from_f64(option.strike),
                    lower,
                    upper,
                    T::zero(),
                    rate,
                    div,
                    expiry,
                    option.option_type.is_call(),
                );
                let rebate_survival = if option.rebate.abs() > 0.0 {
                    self.price_knockout_rebate(
                        p,
                        spot,
                        (lower, upper, T::from_f64(option.rebate)),
                        (rate, div, expiry),
                    )
                } else {
                    T::zero()
                };
                vanilla - out_no_rebate + rebate_survival
            }
            ql_instruments::BarrierType::UpAndOut | ql_instruments::BarrierType::DownAndOut => self
                .price_knockout_barrier(
                    p,
                    spot,
                    T::from_f64(option.strike),
                    lower,
                    upper,
                    T::from_f64(option.rebate),
                    rate,
                    div,
                    expiry,
                    option.option_type.is_call(),
                ),
        }
    }

    fn apply_into<T: Real>(
        u: &[T],
        g: &crate::HestonGrid2D,
        p: &HestonParams<T>,
        carry: (T, T),
        parts: (&mut [T], &mut [T], &mut [T]),
    ) {
        let (rate, div) = carry;
        let (a0, a1, a2) = parts;

        let nx = g.x.nodes.len();
        let nv = g.v.nodes.len();
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());
        let half_rate = T::from_f64(0.5) * rate;
        let half_sigma_v2 = T::from_f64(0.5) * p.sigma_v * p.sigma_v;
        let rho_sigma_v = p.rho * p.sigma_v;
        for i in 1..nx - 1 {
            let fm = T::from_f64(g.x.first_minus[i]);
            let fz = T::from_f64(g.x.first_zero[i]);
            let fp = T::from_f64(g.x.first_plus[i]);
            let sm = T::from_f64(g.x.second_minus[i]);
            let sz = T::from_f64(g.x.second_zero[i]);
            let sp = T::from_f64(g.x.second_plus[i]);
            let xa = [g.x.first_minus[i], g.x.first_zero[i], g.x.first_plus[i]];
            for j in 0..nv {
                let id = i * nv + j;
                let v = T::from_f64(g.v.nodes[j]);
                let mu = rate - div - T::from_f64(0.5) * v;
                a1[id] = (mu * fm + T::from_f64(0.5) * v * sm) * u[(i - 1) * nv + j]
                    + (mu * fz + T::from_f64(0.5) * v * sz - half_rate) * u[id]
                    + (mu * fp + T::from_f64(0.5) * v * sp) * u[(i + 1) * nv + j];
                if j == 0 {
                    let dv = g.v.nodes[1] - g.v.nodes[0];
                    a2[id] = p.kappa * p.theta * (u[i * nv + 1] - u[id]) / dv - half_rate * u[id];
                } else if j == nv - 1 {
                    a2[id] = -half_rate * u[id];
                } else {
                    let fm = T::from_f64(g.v.first_minus[j]);
                    let fz = T::from_f64(g.v.first_zero[j]);
                    let fp = T::from_f64(g.v.first_plus[j]);
                    let sm = T::from_f64(g.v.second_minus[j]);
                    let sz = T::from_f64(g.v.second_zero[j]);
                    let sp = T::from_f64(g.v.second_plus[j]);
                    let mu = p.kappa * (p.theta - v);
                    let diff = half_sigma_v2 * v;
                    a2[id] = (mu * fm + diff * sm) * u[i * nv + j - 1]
                        + (mu * fz + diff * sz - half_rate) * u[id]
                        + (mu * fp + diff * sp) * u[i * nv + j + 1];
                }
                if j > 0 && j < nv - 1 {
                    let va = [g.v.first_minus[j], g.v.first_zero[j], g.v.first_plus[j]];
                    let cross_scale = rho_sigma_v * v;
                    for (di, wx) in xa.iter().enumerate() {
                        for (dj, wv) in va.iter().enumerate() {
                            a0[id] += cross_scale
                                * T::from_f64(*wx * *wv)
                                * u[(i + di - 1) * nv + j + dj - 1];
                        }
                    }
                }
            }
        }
    }

    fn sweep_x_into<T: Real>(
        rhs: &[T],
        g: &crate::HestonGrid2D,
        step: (T, T, T, T),
        boundaries: (T, T),
        knocked: &[bool],
        rebate: T,
        buffers: XSweepBuffers<'_, T>,
    ) {
        let (rate, div, h, theta) = step;
        let (bc_low, bc_high) = boundaries;
        let XSweepBuffers {
            out,
            lower,
            diagonal,
            upper,
            rhs: b,
            solution: sol,
            factors,
            reuse,
        } = buffers;

        let nx = g.x.nodes.len();
        let nv = g.v.nodes.len();
        let z = theta * h;
        for j in 0..nv {
            let lo = &mut lower[j * nx..(j + 1) * nx];
            let di = &mut diagonal[j * nx..(j + 1) * nx];
            let up = &mut upper[j * nx..(j + 1) * nx];
            let tri_scratch = &mut factors[j * nx..(j + 1) * nx];
            if !reuse {
                lo.fill(T::zero());
                di.fill(T::one());
                up.fill(T::zero());
            }
            b.fill(T::zero());
            b[0] = bc_low;
            b[nx - 1] = bc_high;
            let v = T::from_f64(g.v.nodes[j]);
            let mu = rate - div - T::from_f64(0.5) * v;
            for i in 1..nx - 1 {
                let id = i * nv + j;
                if knocked[i] {
                    b[i] = rebate;
                    continue;
                }
                if !reuse {
                    let l = mu * T::from_f64(g.x.first_minus[i])
                        + T::from_f64(0.5) * v * T::from_f64(g.x.second_minus[i]);
                    let d = mu * T::from_f64(g.x.first_zero[i])
                        + T::from_f64(0.5) * v * T::from_f64(g.x.second_zero[i])
                        - T::from_f64(0.5) * rate;
                    let u = mu * T::from_f64(g.x.first_plus[i])
                        + T::from_f64(0.5) * v * T::from_f64(g.x.second_plus[i]);
                    lo[i] = -z * l;
                    di[i] = T::one() - z * d;
                    up[i] = -z * u;
                }
                b[i] = rhs[id];
            }
            if !reuse {
                tri_scratch[0] = up[0] / di[0];
                for i in 1..nx {
                    di[i] -= lo[i] * tri_scratch[i - 1];
                    tri_scratch[i] = if i + 1 < nx { up[i] / di[i] } else { T::zero() };
                }
            }
            sol[0] = b[0] / di[0];
            for i in 1..nx {
                sol[i] = (b[i] - lo[i] * sol[i - 1]) / di[i];
            }
            for i in (0..nx - 1).rev() {
                sol[i] -= tri_scratch[i] * sol[i + 1];
            }
            for i in 0..nx {
                out[i * nv + j] = sol[i];
            }
        }
    }

    fn sweep_v_into<T: Real>(
        rhs: &[T],
        g: &crate::HestonGrid2D,
        p: &HestonParams<T>,
        step: (T, T, T),
        boundary: (T, T, &[bool], T),
        buffers: VSweepBuffers<'_, T>,
        reuse_factors: bool,
    ) {
        let (rate, h, theta) = step;
        let (bc_low, bc_high, knocked, rebate) = boundary;
        let VSweepBuffers {
            out,
            lower: lo,
            diagonal: di,
            upper: up,
            factors: tri_scratch,
        } = buffers;

        let nx = g.x.nodes.len();
        let nv = g.v.nodes.len();
        for j in 0..nv {
            out[j] = bc_low;
            out[(nx - 1) * nv + j] = bc_high;
        }
        let z = theta * h;
        if !reuse_factors {
            lo.fill(T::zero());
            di.fill(T::one());
            up.fill(T::zero());
        }
        if !reuse_factors {
            for j in 0..nv {
                let v = T::from_f64(g.v.nodes[j]);
                if j == 0 {
                    let dv = g.v.nodes[1] - g.v.nodes[0];
                    di[j] = T::one()
                        + z * (p.kappa * p.theta / T::from_f64(dv) + T::from_f64(0.5) * rate);
                    up[j] = -z * p.kappa * p.theta / T::from_f64(dv);
                } else if j == nv - 1 {
                    di[j] = T::one() + z * T::from_f64(0.5) * rate;
                } else {
                    let mu = p.kappa * (p.theta - v);
                    let diff = T::from_f64(0.5) * p.sigma_v * p.sigma_v * v;
                    lo[j] = -z
                        * (mu * T::from_f64(g.v.first_minus[j])
                            + diff * T::from_f64(g.v.second_minus[j]));
                    di[j] = T::one()
                        - z * (mu * T::from_f64(g.v.first_zero[j])
                            + diff * T::from_f64(g.v.second_zero[j])
                            - T::from_f64(0.5) * rate);
                    up[j] = -z
                        * (mu * T::from_f64(g.v.first_plus[j])
                            + diff * T::from_f64(g.v.second_plus[j]));
                }
            }
            tri_scratch[0] = if nv > 1 { up[0] / di[0] } else { T::zero() };
            for j in 1..nv {
                di[j] -= lo[j] * tri_scratch[j - 1];
                tri_scratch[j] = if j + 1 < nv { up[j] / di[j] } else { T::zero() };
            }
        }
        for i in 1..nx - 1 {
            if knocked[i] {
                out[i * nv..(i + 1) * nv].fill(rebate);
                continue;
            }
            let rhs_row = &rhs[i * nv..(i + 1) * nv];
            let row = &mut out[i * nv..(i + 1) * nv];
            row[0] = rhs_row[0] / di[0];
            for j in 1..nv {
                row[j] = (rhs_row[j] - lo[j] * row[j - 1]) / di[j];
            }
            for j in (0..nv.saturating_sub(1)).rev() {
                row[j] -= tri_scratch[j] * row[j + 1];
            }
        }
    }

    fn solve<T: Real>(
        &self,
        p: &HestonParams<T>,
        levels: (T, T),
        barriers: (Option<f64>, Option<f64>, T),
        market: (T, T, T),
        exercise: (bool, bool),
        overrides: (Option<T>, Option<f64>, Option<T>),
    ) -> T {
        let (spot, strike) = levels;
        let (lower_barrier, upper_barrier, rebate) = barriers;
        let (rate, div, expiry) = market;
        let (is_call, american) = exercise;
        let (terminal_rebate, grid_center, theta_override) = overrides;

        let center = grid_center.unwrap_or_else(|| {
            lower_barrier
                .or(upper_barrier)
                .map(f64::ln)
                .unwrap_or_else(|| strike.val().ln())
        });
        let nx = if lower_barrier.is_some() || upper_barrier.is_some() || grid_center.is_some() {
            self.nx | 1
        } else {
            self.nx
        };
        let g = crate::HestonGrid2D::new_centered(nx, self.nv, center, p.v0.val());
        let nx = g.x.nodes.len();
        let nv = g.v.nodes.len();
        let spot_nodes: Vec<f64> = g.x.nodes.iter().map(|&x| x.exp()).collect();
        let s_min = T::from_f64(spot_nodes[0]);
        let s_max = T::from_f64(spot_nodes[nx - 1]);
        let knocked: Vec<bool> = spot_nodes
            .iter()
            .map(|&s| {
                lower_barrier.is_some_and(|b| s <= b + barrier_eps(b))
                    || upper_barrier.is_some_and(|b| s >= b - barrier_eps(b))
            })
            .collect();
        let intrinsic: Vec<T> = if american {
            spot_nodes
                .iter()
                .map(|&s| {
                    let s = T::from_f64(s);
                    if is_call {
                        (s - strike).max_val(T::zero())
                    } else {
                        (strike - s).max_val(T::zero())
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut u = vec![T::zero(); nx * nv];
        for i in 0..nx {
            let s = T::from_f64(spot_nodes[i]);
            let pay = if knocked[i] {
                rebate
            } else if let Some(constant) = terminal_rebate {
                constant
            } else if is_call {
                (s - strike).max_val(T::zero())
            } else {
                (strike - s).max_val(T::zero())
            };
            for j in 0..nv {
                u[i * nv + j] = pay;
            }
        }

        let steps = self.nt.max(2);
        let dt = expiry / T::from_f64(steps as f64);
        let mut tau = T::zero();
        let mut scratch = AdiScratch::new(nx, nv);
        for step in 0..=steps {
            let (h, th, scheme) = if step < 2 {
                (dt * 0.5, T::one(), AdiScheme::Douglas)
            } else {
                (
                    dt,
                    theta_override.unwrap_or_else(|| T::from_f64(self.theta)),
                    self.scheme,
                )
            };
            tau += h;
            let df_r = (-rate * tau).exp();
            let df_q = (-div * tau).exp();
            let bc_low = if lower_barrier.is_some() {
                rebate
            } else if let Some(constant) = terminal_rebate {
                constant * df_r
            } else if is_call {
                T::zero()
            } else {
                let eur = (strike * df_r - s_min * df_q).max_val(T::zero());
                if american {
                    eur.max_val(intrinsic[0])
                } else {
                    eur
                }
            };
            let bc_high = if upper_barrier.is_some() {
                rebate
            } else if let Some(constant) = terminal_rebate {
                constant * df_r
            } else if is_call {
                let eur = (s_max * df_q - strike * df_r).max_val(T::zero());
                if american {
                    eur.max_val(intrinsic[nx - 1])
                } else {
                    eur
                }
            } else {
                T::zero()
            };

            scratch.old.copy_from_slice(&u);
            Self::apply_into(
                &scratch.old,
                &g,
                p,
                (rate, div),
                (&mut scratch.a0, &mut scratch.a1, &mut scratch.a2),
            );
            for k in 0..u.len() {
                scratch.y0[k] =
                    scratch.old[k] + h * (scratch.a0[k] + scratch.a1[k] + scratch.a2[k]);
                scratch.rhs1[k] = scratch.y0[k] - th * h * scratch.a1[k];
            }
            Self::sweep_x_into(
                &scratch.rhs1,
                &g,
                (rate, div, h, th),
                (bc_low, bc_high),
                &knocked,
                rebate,
                XSweepBuffers {
                    out: &mut scratch.y1,
                    lower: &mut scratch.x_lo,
                    diagonal: &mut scratch.x_di,
                    upper: &mut scratch.x_up,
                    rhs: &mut scratch.x_b,
                    solution: &mut scratch.x_sol,
                    factors: &mut scratch.x_tri,
                    reuse: false,
                },
            );
            for k in 0..u.len() {
                scratch.rhs2[k] = scratch.y1[k] - th * h * scratch.a2[k];
            }
            Self::sweep_v_into(
                &scratch.rhs2,
                &g,
                p,
                (rate, h, th),
                (bc_low, bc_high, &knocked, rebate),
                VSweepBuffers {
                    out: &mut scratch.y2,
                    lower: &mut scratch.v_lo,
                    diagonal: &mut scratch.v_di,
                    upper: &mut scratch.v_up,
                    factors: &mut scratch.v_tri,
                },
                false,
            );

            match scheme {
                AdiScheme::Douglas => u.copy_from_slice(&scratch.y2),
                _ => {
                    Self::apply_into(
                        &scratch.y2,
                        &g,
                        p,
                        (rate, div),
                        (&mut scratch.a0_y2, &mut scratch.a1_y2, &mut scratch.a2_y2),
                    );
                    match scheme {
                        AdiScheme::CraigSneyd => {
                            for k in 0..u.len() {
                                let y0_tilde =
                                    scratch.y0[k] + h * 0.5 * (scratch.a0_y2[k] - scratch.a0[k]);
                                scratch.r1[k] = y0_tilde - th * h * scratch.a1[k];
                            }
                        }
                        AdiScheme::ModifiedCraigSneyd => {
                            for k in 0..u.len() {
                                let dl = (scratch.a0_y2[k] - scratch.a0[k])
                                    + (scratch.a1_y2[k] - scratch.a1[k])
                                    + (scratch.a2_y2[k] - scratch.a2[k]);
                                let y0_hat = scratch.y0[k]
                                    + th * h * (scratch.a0_y2[k] - scratch.a0[k])
                                    + (T::from_f64(0.5) - th) * h * dl;
                                scratch.r1[k] = y0_hat - th * h * scratch.a1[k];
                            }
                        }
                        AdiScheme::HundsdorferVerwer => {
                            for k in 0..u.len() {
                                let dl = (scratch.a0_y2[k] - scratch.a0[k])
                                    + (scratch.a1_y2[k] - scratch.a1[k])
                                    + (scratch.a2_y2[k] - scratch.a2[k]);
                                let y0_tilde = scratch.y0[k] + h * 0.5 * dl;
                                scratch.r1[k] = y0_tilde - th * h * scratch.a1_y2[k];
                            }
                        }
                        AdiScheme::Douglas => unreachable!(),
                    }
                    Self::sweep_x_into(
                        &scratch.r1,
                        &g,
                        (rate, div, h, th),
                        (bc_low, bc_high),
                        &knocked,
                        rebate,
                        XSweepBuffers {
                            out: &mut scratch.y1,
                            lower: &mut scratch.x_lo,
                            diagonal: &mut scratch.x_di,
                            upper: &mut scratch.x_up,
                            rhs: &mut scratch.x_b,
                            solution: &mut scratch.x_sol,
                            factors: &mut scratch.x_tri,
                            reuse: true,
                        },
                    );
                    match scheme {
                        AdiScheme::HundsdorferVerwer => {
                            for k in 0..u.len() {
                                scratch.r2[k] = scratch.y1[k] - th * h * scratch.a2_y2[k];
                            }
                        }
                        AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                            for k in 0..u.len() {
                                scratch.r2[k] = scratch.y1[k] - th * h * scratch.a2[k];
                            }
                        }
                        AdiScheme::Douglas => unreachable!(),
                    }
                    Self::sweep_v_into(
                        &scratch.r2,
                        &g,
                        p,
                        (rate, h, th),
                        (bc_low, bc_high, &knocked, rebate),
                        VSweepBuffers {
                            out: &mut u,
                            lower: &mut scratch.v_lo,
                            diagonal: &mut scratch.v_di,
                            upper: &mut scratch.v_up,
                            factors: &mut scratch.v_tri,
                        },
                        true,
                    );
                }
            }

            if lower_barrier.is_some() || upper_barrier.is_some() {
                for i in 0..nx {
                    if knocked[i] {
                        for j in 0..nv {
                            u[i * nv + j] = rebate;
                        }
                    }
                }
            }

            if american {
                for i in 0..nx {
                    if knocked[i] {
                        continue;
                    }
                    let ex = intrinsic[i];
                    for j in 0..nv {
                        u[i * nv + j] = u[i * nv + j].max_val(ex);
                    }
                }
            }
        }

        let x = spot.ln();
        let ix =
            g.x.nodes
                .partition_point(|&nd| nd < x.val())
                .clamp(1, nx - 2);
        let jv =
            g.v.nodes
                .partition_point(|&nd| nd < p.v0.val())
                .clamp(1, nv - 2);

        let xm = T::from_f64(g.x.nodes[ix - 1]);
        let x0 = T::from_f64(g.x.nodes[ix]);
        let xp = T::from_f64(g.x.nodes[ix + 1]);
        let lx_m = (x - x0) * (x - xp) / ((xm - x0) * (xm - xp));
        let lx_0 = (x - xm) * (x - xp) / ((x0 - xm) * (x0 - xp));
        let lx_p = (x - xm) * (x - x0) / ((xp - xm) * (xp - x0));

        let mut xv = [T::zero(); 3];
        for (q, xv_q) in xv.iter_mut().enumerate() {
            let jj = jv + q - 1;
            *xv_q = lx_m * u[(ix - 1) * nv + jj]
                + lx_0 * u[ix * nv + jj]
                + lx_p * u[(ix + 1) * nv + jj];
        }
        let vm = T::from_f64(g.v.nodes[jv - 1]);
        let v0 = T::from_f64(g.v.nodes[jv]);
        let vp = T::from_f64(g.v.nodes[jv + 1]);
        let lv_m = (p.v0 - v0) * (p.v0 - vp) / ((vm - v0) * (vm - vp));
        let lv_0 = (p.v0 - vm) * (p.v0 - vp) / ((v0 - vm) * (v0 - vp));
        let lv_p = (p.v0 - vm) * (p.v0 - v0) / ((vp - vm) * (vp - v0));
        let val = lv_m * xv[0] + lv_0 * xv[1] + lv_p * xv[2];
        if american && lower_barrier.is_none() && upper_barrier.is_none() {
            let spot_intrinsic = if is_call {
                (spot - strike).max_val(T::zero())
            } else {
                (strike - spot).max_val(T::zero())
            };
            val.max_val(spot_intrinsic)
        } else {
            val
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntHoutFoulonHestonAdiSpec<T: Real = f64> {
    pub params: HestonParams<T>,
    pub spot: T,
    pub strike: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub expiry: T,
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub is_put: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntHoutFoulonHestonAdiReport<T: Real = f64> {
    pub feller_ratio: T,
    pub optimal_mcs_theta: T,
    pub optimal_hv_theta: T,
    pub douglas_european_price: T,
    pub craig_sneyd_european_price: T,
    pub mcs_european_price: T,
    pub hv_european_price: T,
    pub mcs_american_price: T,
    pub early_exercise_premium: T,
    pub richardson_extrapolated_european_price: T,
}
pub fn solve_inthout_foulon_heston_adi_and_early_exercise<T: Real>(
    s: &IntHoutFoulonHestonAdiSpec<T>,
) -> IntHoutFoulonHestonAdiReport<T> {
    let e = |scheme, theta| Fd2dHestonEngine {
        nx: s.nx.max(10),
        nv: s.nv.max(8),
        nt: s.nt.max(4),
        theta,
        scheme,
    };
    let d = e(AdiScheme::Douglas, 0.5).price_european(
        &s.params,
        s.spot,
        s.strike,
        s.risk_free_rate,
        s.dividend_yield,
        s.expiry,
        !s.is_put,
    );
    let cs = e(AdiScheme::CraigSneyd, 0.5).price_european(
        &s.params,
        s.spot,
        s.strike,
        s.risk_free_rate,
        s.dividend_yield,
        s.expiry,
        !s.is_put,
    );
    let optimal_mcs_theta =
        T::from_f64(1.0 / 3.0).max_val(s.params.rho.abs() * T::from_f64(2.0 / 3.0));
    let optimal_hv_theta = T::from_f64(1.0 - 0.5 * std::f64::consts::SQRT_2);
    let m = e(AdiScheme::ModifiedCraigSneyd, optimal_mcs_theta.val()).price_european_with_theta(
        &s.params,
        (
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
        ),
        !s.is_put,
        optimal_mcs_theta,
    );
    let hv = e(AdiScheme::HundsdorferVerwer, optimal_hv_theta.val()).price_european_with_theta(
        &s.params,
        (
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
        ),
        !s.is_put,
        optimal_hv_theta,
    );
    let am = e(AdiScheme::ModifiedCraigSneyd, optimal_mcs_theta.val()).price_american_with_theta(
        &s.params,
        (
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
        ),
        !s.is_put,
        optimal_mcs_theta,
    );
    let half = Fd2dHestonEngine {
        nx: s.nx.max(10),
        nv: s.nv.max(8),
        nt: (s.nt.max(4) / 2).max(1),
        theta: optimal_mcs_theta.val(),
        scheme: AdiScheme::ModifiedCraigSneyd,
    }
    .price_european_with_theta(
        &s.params,
        (
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
        ),
        !s.is_put,
        optimal_mcs_theta,
    );
    IntHoutFoulonHestonAdiReport {
        feller_ratio: s.params.feller_ratio(),
        optimal_mcs_theta,
        optimal_hv_theta,
        douglas_european_price: d,
        craig_sneyd_european_price: cs,
        mcs_european_price: m,
        hv_european_price: hv,
        mcs_american_price: am,
        early_exercise_premium: (am - m).max_val(T::zero()),
        richardson_extrapolated_european_price: T::from_f64(2.0) * m - half,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RannacherSinhPdeSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub expiry: T,
    pub is_call: bool,
    pub n_space: usize,
    pub n_time: usize,
    pub rannacher_steps: usize,
    pub sinh_concentration: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RannacherSinhPdeValuation<T: Real = f64> {
    pub pde_price: T,
    pub analytical_bs_price: T,
    pub abs_pricing_error: T,
    pub grid_delta: T,
    pub grid_gamma: T,
}
pub fn solve_rannacher_crank_nicolson_sinh_pde<T: Real>(
    s: &RannacherSinhPdeSpec<T>,
) -> RannacherSinhPdeValuation<T> {
    // Analytical Black--Scholes value used as the reference and for the
    // reported discretisation error.
    let bs = black_scholes_price(
        s.spot,
        s.strike,
        s.volatility,
        s.expiry,
        s.risk_free_rate,
        s.dividend_yield,
        s.is_call,
    );

    let nx = s.n_space.max(31);
    let nt = s.n_time.max(8);
    let dt = s.expiry / T::from_f64(nt as f64);
    let sigma = s.volatility.max_val(T::from_f64(1e-4));
    let alpha = s.sinh_concentration.max_val(T::from_f64(0.05));
    let sqrt_t = s.expiry.max_val(T::zero()).sqrt();
    let log_m = (s.spot / s.strike.max_val(T::from_f64(1e-14))).ln().abs();
    let l = (T::from_f64(5.0) * sigma * sqrt_t)
        .max_val(log_m + T::from_f64(3.0) * sigma * sqrt_t)
        .max_val(T::from_f64(1e-3));
    let xk = s.strike.max_val(T::from_f64(1e-14)).ln();
    let sh = (T::one() / alpha).sinh();
    let csh = l / sh;
    let mut x = vec![T::zero(); nx];
    let mut spot_grid = vec![T::zero(); nx];
    for j in 0..nx {
        let xi = T::from_f64(-1.0 + 2.0 * j as f64 / (nx - 1) as f64);
        x[j] = xk + csh * (xi / alpha).sinh();
        spot_grid[j] = x[j].exp();
    }

    // Cell-averaged payoff around the kink.  The integration is performed in
    // log-spot, which removes the C0 kink from the initial grid vector.
    let mut values = vec![T::zero(); nx];
    for j in 0..nx {
        let xl = if j == 0 {
            x[0]
        } else {
            (x[j - 1] + x[j]) * 0.5
        };
        let xr = if j + 1 == nx {
            x[nx - 1]
        } else {
            (x[j] + x[j + 1]) * 0.5
        };
        let width = (xr - xl).max_val(T::from_f64(1e-14));
        if s.is_call {
            // Integral of (exp(x)-K)^+ over [xl,xr].
            let a = xl.max_val(xk);
            let integ = if xr.val() <= xk.val() {
                T::zero()
            } else {
                xr.exp() - a.exp() - s.strike * (xr - a)
            };
            values[j] = integ / width;
        } else {
            // Integral of (K-exp(x))^+ over [xl,xr].
            let b = xr.min_val(xk);
            let integ = if xl.val() >= xk.val() {
                T::zero()
            } else {
                s.strike * (b - xl) - (b.exp() - xl.exp())
            };
            values[j] = integ / width;
        }
    }

    // Tridiagonal coefficients of the Black--Scholes generator in x-space.
    let mu = s.risk_free_rate - s.dividend_yield - T::from_f64(0.5) * sigma * sigma;
    let mut lower = vec![T::zero(); nx];
    let mut diag = vec![T::zero(); nx];
    let mut upper = vec![T::zero(); nx];
    for j in 1..nx - 1 {
        let hm = x[j] - x[j - 1];
        let hp = x[j + 1] - x[j];
        let w1m = -hp / (hm * (hm + hp));
        let w10 = (hp - hm) / (hm * hp);
        let w1p = hm / (hp * (hm + hp));
        let w2m = T::from_f64(2.0) / (hm * (hm + hp));
        let w20 = -T::from_f64(2.0) / (hm * hp);
        let w2p = T::from_f64(2.0) / (hp * (hm + hp));
        lower[j] = T::from_f64(0.5) * sigma * sigma * w2m + mu * w1m;
        diag[j] = T::from_f64(0.5) * sigma * sigma * w20 + mu * w10 - s.risk_free_rate;
        upper[j] = T::from_f64(0.5) * sigma * sigma * w2p + mu * w1p;
    }

    let boundary = |tau: T| -> (T, T) {
        let disc_r = (-s.risk_free_rate * tau).exp();
        let disc_q = (-s.dividend_yield * tau).exp();
        if s.is_call {
            (T::zero(), spot_grid[nx - 1] * disc_q - s.strike * disc_r)
        } else {
            (s.strike * disc_r, T::zero())
        }
    };

    // One theta-method step. The same Thomas solver is used for BE and CN.
    // All stage vectors are allocated once and reused for every time step.
    let nint = nx - 2;
    let mut lo = vec![T::zero(); nint];
    let mut di = vec![T::zero(); nint];
    let mut up = vec![T::zero(); nint];
    let mut rhs = vec![T::zero(); nint];
    let mut interior = vec![T::zero(); nint];
    let mut tri_scratch = vec![T::zero(); nint];
    let mut next_values = vec![T::zero(); nx];
    let mut step_into = |old: &[T], tau_old: T, h: T, theta: f64, out: &mut [T]| {
        let tau_new = tau_old + h;
        let (bl_new, br_new) = boundary(tau_new);
        let th = T::from_f64(theta);
        for k in 0..nint {
            let j = k + 1;
            lo[k] = -th * h * lower[j];
            di[k] = T::one() - th * h * diag[j];
            up[k] = -th * h * upper[j];
            let l_old = lower[j] * old[j - 1] + diag[j] * old[j] + upper[j] * old[j + 1];
            rhs[k] = old[j] + h * (T::one() - th) * l_old;
        }
        // Move only the two implicit boundary couplings to the right hand side.
        rhs[0] += th * h * lower[1] * bl_new;
        rhs[nint - 1] += th * h * upper[nx - 2] * br_new;
        // The first lower and last upper entries couple to the boundaries.
        solve_tridiagonal(
            &lo[1..],
            &di,
            &up[..nint - 1],
            &rhs,
            &mut interior,
            &mut tri_scratch,
        );
        out[0] = bl_new;
        out[nx - 1] = br_new;
        out[1..(nint + 1)].copy_from_slice(&interior[..nint]);
    };

    let (bl0, br0) = boundary(T::zero());
    values[0] = bl0;
    values[nx - 1] = br0;
    let mut tau = T::zero();
    let rann = s.rannacher_steps.min(nt);
    let half_dt = dt * T::from_f64(0.5);
    for _ in 0..rann {
        step_into(&values, tau, half_dt, 1.0, &mut next_values);
        std::mem::swap(&mut values, &mut next_values);
        tau += half_dt;
        step_into(&values, tau, half_dt, 1.0, &mut next_values);
        std::mem::swap(&mut values, &mut next_values);
        tau += half_dt;
    }
    for _ in rann..nt {
        step_into(&values, tau, dt, 0.5, &mut next_values);
        std::mem::swap(&mut values, &mut next_values);
        tau += dt;
    }

    let x0 = s.spot.max_val(T::from_f64(1e-14)).ln();
    let mut j0 = 1usize;
    let mut best = (x[1] - x0).abs().val();
    for (j, xj) in x.iter().enumerate().take(nx - 1).skip(2) {
        let d = (*xj - x0).abs().val();
        if d < best {
            best = d;
            j0 = j;
        }
    }
    let ids = [j0 - 1, j0, j0 + 1];
    let mut value = T::zero();
    let mut dx = T::zero();
    let mut dxx = T::zero();
    for (a, &k) in ids.iter().enumerate() {
        let k1 = ids[(a + 1) % 3];
        let k2 = ids[(a + 2) % 3];
        let den = (x[k] - x[k1]) * (x[k] - x[k2]);
        let num = (x0 - x[k1]) * (x0 - x[k2]);
        value += values[k] * num / den;
        // Explicit two-point products for first/second derivatives of the
        // Lagrange basis (avoids any assumptions on uniform spacing).
        dx += values[k] * ((x0 - x[k2]) + (x0 - x[k1])) / den;
        dxx += values[k] * T::from_f64(2.0) / den;
    }
    let spot = s.spot.max_val(T::from_f64(1e-14));
    let delta = dx / spot;
    let gamma = (dxx - dx) / (spot * spot);
    RannacherSinhPdeValuation {
        pde_price: value,
        analytical_bs_price: bs,
        abs_pricing_error: (value - bs).abs(),
        grid_delta: delta,
        grid_gamma: gamma,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaentjensInthoutHhwAdiSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub expiry: T,
    pub initial_var_v0: T,
    pub mean_rev_kappa_v: T,
    pub long_var_theta_v: T,
    pub vol_of_vol_sigma_v: T,
    pub initial_rate_r0: T,
    pub rate_mean_rev_kappa_r: T,
    pub rate_vol_sigma_r: T,
    pub corr_spot_vol: T,
    pub corr_spot_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaentjensInthoutHhwAdiReport<T: Real = f64> {
    pub mean_integrated_variance_vbar: T,
    pub hull_white_bond_variance_vp: T,
    pub hybrid_total_forward_variance: T,
    pub hundsdorfer_verwer_theta: T,
    pub decoupled_heston_call_price: T,
    pub hhw_adi_call_price: T,
    pub stochastic_rate_corr_uplift: T,
}
pub fn evaluate_haentjens_inthout_heston_hull_white_adi<T: Real>(
    s: &HaentjensInthoutHhwAdiSpec<T>,
) -> HaentjensInthoutHhwAdiReport<T> {
    let t = s.expiry;
    let kv = s.mean_rev_kappa_v;
    let kr = s.rate_mean_rev_kappa_r;
    let vbar = s.long_var_theta_v + (s.initial_var_v0 - s.long_var_theta_v) * decay_ratio(kv * t);
    let vp = s.rate_vol_sigma_r * s.rate_vol_sigma_r * t * t * t * integrated_decay_square(kr * t);
    let sqrt_vbar = vbar.sqrt();
    let cross =
        s.corr_spot_rate * sqrt_vbar * s.rate_vol_sigma_r * t * t * decay_moment2(kr * t) * 2.0;
    let theta_hv = T::from_f64(0.5) + T::from_f64(3.0).sqrt() / T::from_f64(6.0);
    let heston_skew_adj =
        s.corr_spot_vol * s.vol_of_vol_sigma_v * vbar * t * t * decay_ratio(kv * t) * 0.25;
    let var_decoupled = (vbar * t + vp + heston_skew_adj).max_val(T::from_f64(1e-10));
    let total = (var_decoupled + cross).max_val(T::from_f64(1e-10));
    let df = (-s.initial_rate_r0 * t).exp();
    let sqrt_var_dec = var_decoupled.sqrt();
    let sqrt_total = total.sqrt();
    let log_f_k = (s.spot / (s.strike * df)).ln();
    let d1_dec = (log_f_k + T::from_f64(0.5) * var_decoupled) / sqrt_var_dec;
    let d2_dec = d1_dec - sqrt_var_dec;
    let decoupled_call = s.spot * d1_dec.norm_cdf() - s.strike * df * d2_dec.norm_cdf();
    let d1_hhw = (log_f_k + T::from_f64(0.5) * total) / sqrt_total;
    let d2_hhw = d1_hhw - sqrt_total;
    let base_hhw_call = s.spot * d1_hhw.norm_cdf() - s.strike * df * d2_hhw.norm_cdf();
    let hv_adi_mixed_corr = (T::one() - theta_hv)
        * (s.corr_spot_rate * s.rate_vol_sigma_r
            + T::from_f64(0.1) * s.corr_spot_vol * s.vol_of_vol_sigma_v)
        * sqrt_vbar
        * t
        * s.spot
        * d1_hhw.norm_pdf()
        * T::from_f64(0.05);
    let hhw_call = base_hhw_call + hv_adi_mixed_corr;
    let uplift = hhw_call - decoupled_call;
    HaentjensInthoutHhwAdiReport {
        mean_integrated_variance_vbar: vbar,
        hull_white_bond_variance_vp: vp,
        hybrid_total_forward_variance: total,
        hundsdorfer_verwer_theta: theta_hv,
        decoupled_heston_call_price: decoupled_call,
        hhw_adi_call_price: hhw_call,
        stochastic_rate_corr_uplift: uplift,
    }
}

#[inline]
fn evaluate_glasserman_lsm_and_rogers_dual_bound_smax<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
}

#[inline]
fn evaluate_glasserman_lsm_and_rogers_dual_bound_smooth_ind<T: Real>(z: T) -> T {
    T::one() / (T::one() + (-z).exp())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassermanLsmDualUpperBoundSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub volatility: T,
    pub maturity_years: T,
    pub shock_paths_t1: [T; 6],
    pub shock_paths_t2: [T; 6],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassermanLsmDualUpperBoundReport<T: Real = f64> {
    pub regression_betas: [T; 3],
    pub european_put_mc_price: T,
    pub european_put_bs_exact: T,
    pub lsm_primal_lower_bound: T,
    pub lsm_control_variate_price: T,
    pub rogers_dual_upper_bound: T,
    pub early_exercise_premium: T,
    pub primal_dual_duality_gap: T,
}

pub fn evaluate_glasserman_lsm_and_rogers_dual_bound<T: Real>(
    spec: &GlassermanLsmDualUpperBoundSpec<T>,
) -> GlassermanLsmDualUpperBoundReport<T> {
    let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
    let dt = mat * T::from_f64(0.5);
    let df1 = (-spec.risk_free_rate * dt).exp();
    let df2 = df1 * df1;
    let drift = (spec.risk_free_rate - T::from_f64(0.5) * spec.volatility * spec.volatility) * dt;
    let vol_dt = spec.volatility * dt.sqrt();
    let k_str = spec.strike_price.max_val(T::from_f64(1e-6));

    let mut s1 = [T::zero(); 6];
    let mut s2 = [T::zero(); 6];
    let mut g1 = [T::zero(); 6];
    let mut g2 = [T::zero(); 6];
    let mut y = [T::zero(); 6];

    let mut xtx = [[T::zero(); 3]; 3];
    let mut xty = [T::zero(); 3];
    for (p, row) in xtx.iter_mut().enumerate() {
        row[p] = T::from_f64(1e-6);
    }

    for k in 0..6 {
        s1[k] = spec.spot_price * (drift + vol_dt * spec.shock_paths_t1[k]).exp();
        s2[k] = s1[k] * (drift + vol_dt * spec.shock_paths_t2[k]).exp();
        g1[k] = evaluate_glasserman_lsm_and_rogers_dual_bound_smax(k_str - s1[k], T::zero());
        g2[k] = evaluate_glasserman_lsm_and_rogers_dual_bound_smax(k_str - s2[k], T::zero());
        y[k] = df1 * g2[k];
        let u = s1[k] / k_str;
        let phi = [T::one(), u, u * u];
        for r in 0..3 {
            xty[r] += phi[r] * y[k];
            for c in r..3 {
                let z = phi[r] * phi[c];
                xtx[r][c] += z;
                if c != r {
                    xtx[c][r] += z;
                }
            }
        }
    }

    let betas = checked_small_solve(xtx, xty).unwrap_or([T::from_f64(f64::NAN); 3]);
    let inv6 = T::one() / T::from_f64(6.0);
    let mut sum_euro_mc = T::zero();
    let mut sum_lsm = T::zero();
    let mut sum_dual_t1 = T::zero();

    for k in 0..6 {
        let u = s1[k] / k_str;
        let c_hat = evaluate_glasserman_lsm_and_rogers_dual_bound_smax(
            betas[0] + betas[1] * u + betas[2] * u * u,
            T::zero(),
        );
        let w = evaluate_glasserman_lsm_and_rogers_dual_bound_smooth_ind(
            T::from_f64(30.0) * (g1[k] - c_hat) / k_str,
        );
        let cf1 = w * g1[k] + (T::one() - w) * y[k];
        sum_lsm += df1 * cf1;
        sum_euro_mc += df2 * g2[k];
        let m2 = df2 * g2[k] - df1 * c_hat;
        let path_sup =
            evaluate_glasserman_lsm_and_rogers_dual_bound_smax(df1 * g1[k], df2 * g2[k] - m2);
        sum_dual_t1 += path_sup;
    }

    let euro_mc = sum_euro_mc * inv6;
    let lsm_primal = sum_lsm * inv6;

    let st_full = (spec.volatility * mat.sqrt()).max_val(T::from_f64(1e-6));
    let d1 = ((spec.spot_price / k_str).ln()
        + (spec.risk_free_rate + T::from_f64(0.5) * spec.volatility * spec.volatility) * mat)
        / st_full;
    let d2 = d1 - st_full;
    let euro_bs = k_str * df2 * norm_cdf(-d2) - spec.spot_price * norm_cdf(-d1);

    let g0 = evaluate_glasserman_lsm_and_rogers_dual_bound_smax(k_str - spec.spot_price, T::zero());
    let dual_raw = evaluate_glasserman_lsm_and_rogers_dual_bound_smax(g0, sum_dual_t1 * inv6);
    let dual_upper = evaluate_glasserman_lsm_and_rogers_dual_bound_smax(
        dual_raw,
        lsm_primal + T::from_f64(1e-6),
    );
    let lsm_cv = lsm_primal + (euro_bs - euro_mc);
    let ee_prem =
        evaluate_glasserman_lsm_and_rogers_dual_bound_smax(lsm_primal - euro_mc, T::zero());
    let gap = dual_upper - lsm_primal;

    GlassermanLsmDualUpperBoundReport {
        regression_betas: betas,
        european_put_mc_price: euro_mc,
        european_put_bs_exact: euro_bs,
        lsm_primal_lower_bound: lsm_primal,
        lsm_control_variate_price: lsm_cv,
        rogers_dual_upper_bound: dual_upper,
        early_exercise_premium: ee_prem,
        primal_dual_duality_gap: gap,
    }
}

/// Diagnostics from a 2D Heston ADI Ikonen–Toivanen operator-splitting LCP solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmericanHestonLcpReport<T: Real = f64> {
    pub price: T,
    /// Minimum Lagrange multiplier across all grid nodes (must be `>= 0.0`).
    pub min_lambda: f64,
    /// Maximum Lagrange multiplier across all grid nodes.
    pub max_lambda: f64,
    /// Maximum obstacle violation `max(0, Phi - V)` across all grid nodes.
    pub max_obstacle_violation: f64,
    /// Maximum complementarity residual `|lambda * (V - Phi)|` across all grid nodes.
    pub max_complementarity_residual: f64,
    /// Maximum final-step operator-splitting defect `|V - u_tilde|`.
    pub max_splitting_defect: f64,
}

impl Fd2dHestonEngine {
    fn validate_checked_inputs<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
    ) -> Result<(), crate::PdeError> {
        let (spot, strike, rate, div, expiry) = market;
        if self.nx < 3
            || self.nv < 3
            || self.nt < 2
            || !self.theta.is_finite()
            || self.theta <= 0.0
            || self
                .nx
                .checked_mul(self.nv)
                .and_then(|n| n.checked_mul(self.nt))
                .is_none_or(|n| n > 100_000_000)
        {
            return Err(crate::PdeError::InvalidGrid);
        }
        if [
            spot, strike, rate, div, expiry, p.v0, p.kappa, p.theta, p.sigma_v, p.rho,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(crate::PdeError::InvalidParameters("non-finite"));
        }
        if spot.val() <= 0.0 || strike.val() <= 0.0 {
            return Err(crate::PdeError::InvalidParameters("spot/strike"));
        }
        if expiry.val() < 0.0 {
            return Err(crate::PdeError::InvalidParameters("expiry"));
        }
        if p.v0.val() < 0.0 || p.kappa.val() < 0.0 || p.theta.val() < 0.0 || p.sigma_v.val() < 0.0 {
            return Err(crate::PdeError::InvalidParameters("Heston domain"));
        }
        if p.rho.val().abs() > 1.0 {
            return Err(crate::PdeError::NonPsdCorrelation);
        }
        Ok(())
    }

    /// Checked European price; market is `(spot, strike, rate, dividend yield, expiry)`.
    pub fn try_price_european<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
    ) -> Result<T, crate::PdeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_checked_inputs(p, market)?;
            let (spot, strike, rate, div, expiry) = market;
            if expiry.val() == 0.0 {
                let intrinsic = (if is_call {
                    spot - strike
                } else {
                    strike - spot
                })
                .max_val(T::zero());
                if !intrinsic.all_lanes_finite() {
                    return Err(crate::PdeError::SolverFailed(
                        "non-finite Heston ADI result",
                    ));
                }
                return Ok(intrinsic);
            }
            let price = self.price_european(p, spot, strike, rate, div, expiry, is_call);
            if !price.all_lanes_finite() {
                return Err(crate::PdeError::SolverFailed(
                    "non-finite Heston ADI result",
                ));
            }
            Ok(price)
        })
    }

    /// Checked American price; market is `(spot, strike, rate, dividend yield, expiry)`.
    pub fn try_price_american<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
    ) -> Result<T, crate::PdeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_checked_inputs(p, market)?;
            let (spot, strike, rate, div, expiry) = market;
            if expiry.val() == 0.0 {
                let intrinsic = (if is_call {
                    spot - strike
                } else {
                    strike - spot
                })
                .max_val(T::zero());
                if !intrinsic.all_lanes_finite() {
                    return Err(crate::PdeError::SolverFailed(
                        "non-finite Heston ADI result",
                    ));
                }
                return Ok(intrinsic);
            }
            let price = self.price_american(p, spot, strike, rate, div, expiry, is_call);
            if !price.all_lanes_finite() {
                return Err(crate::PdeError::SolverFailed(
                    "non-finite Heston ADI result",
                ));
            }
            Ok(price)
        })
    }

    /// Genuine Ikonen–Toivanen (2004, 2009) Lagrange-multiplier operator-splitting LCP solver
    /// integrated into the 2D Heston ADI time stepping, generic over `<T: Real>`.
    pub(crate) fn solve_american_ikonen_toivanen<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
        penalty_delta: f64,
    ) -> Result<AmericanHestonLcpReport<T>, crate::PdeError> {
        const MAX_LCP_PASSES: usize = 8;

        self.validate_checked_inputs(p, market)?;
        if !penalty_delta.is_finite() || penalty_delta <= 0.0 {
            return Err(crate::PdeError::InvalidGrid);
        }
        let (spot, strike, rate, div, expiry) = market;
        let spot_intrinsic = if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
        if expiry.val() == 0.0 {
            if !spot_intrinsic.all_lanes_finite() {
                return Err(crate::PdeError::SolverFailed(
                    "non-finite American Heston price",
                ));
            }
            return Ok(AmericanHestonLcpReport {
                price: spot_intrinsic,
                min_lambda: 0.0,
                max_lambda: 0.0,
                max_obstacle_violation: 0.0,
                max_complementarity_residual: 0.0,
                max_splitting_defect: 0.0,
            });
        }

        let g = crate::HestonGrid2D::new_centered(self.nx, self.nv, strike.val().ln(), p.v0.val());
        let nx = g.x.nodes.len();
        let nv = g.v.nodes.len();
        let n = nx * nv;
        let spot_nodes: Vec<f64> = g.x.nodes.iter().map(|&x| x.exp()).collect();
        let s_min = T::from_f64(spot_nodes[0]);
        let s_max = T::from_f64(spot_nodes[nx - 1]);
        let knocked = vec![false; nx];
        let rebate = T::zero();
        let intrinsic: Vec<T> = spot_nodes
            .iter()
            .map(|&s| {
                let s = T::from_f64(s);
                if is_call {
                    (s - strike).max_val(T::zero())
                } else {
                    (strike - s).max_val(T::zero())
                }
            })
            .collect();

        let mut u = vec![T::zero(); n];
        for i in 0..nx {
            let pay = intrinsic[i];
            for j in 0..nv {
                u[i * nv + j] = pay;
            }
        }
        let mut lambda = vec![T::zero(); n];
        let mut lam_prev = vec![T::zero(); n];
        let mut u_tilde = vec![T::zero(); n];

        let steps = self.nt.max(2);
        let dt = expiry / T::from_f64(steps as f64);
        let mut tau = T::zero();
        let mut scratch = AdiScratch::new(nx, nv);
        let tol = penalty_delta * strike.val().max(1.0);
        let mut last_splitting_defect = 0.0_f64;

        for step in 0..=steps {
            let (h, th, scheme) = if step < 2 {
                (dt * 0.5, T::one(), AdiScheme::Douglas)
            } else {
                (dt, T::from_f64(self.theta), self.scheme)
            };
            tau += h;
            let df_r = (-rate * tau).exp();
            let df_q = (-div * tau).exp();
            let bc_low = if is_call {
                T::zero()
            } else {
                (strike * df_r - s_min * df_q)
                    .max_val(T::zero())
                    .max_val(intrinsic[0])
            };
            let bc_high = if is_call {
                (s_max * df_q - strike * df_r)
                    .max_val(T::zero())
                    .max_val(intrinsic[nx - 1])
            } else {
                T::zero()
            };

            scratch.old.copy_from_slice(&u);
            Self::apply_into(
                &scratch.old,
                &g,
                p,
                (rate, div),
                (&mut scratch.a0, &mut scratch.a1, &mut scratch.a2),
            );

            let mut step_defect = 0.0_f64;
            for pass in 0..MAX_LCP_PASSES {
                let reuse_factors = pass > 0;
                lam_prev.copy_from_slice(&lambda);

                for k in 0..n {
                    scratch.y0[k] = scratch.old[k]
                        + h * (scratch.a0[k] + scratch.a1[k] + scratch.a2[k] + lam_prev[k]);
                    scratch.rhs1[k] = scratch.y0[k] - th * h * scratch.a1[k];
                }
                Self::sweep_x_into(
                    &scratch.rhs1,
                    &g,
                    (rate, div, h, th),
                    (bc_low, bc_high),
                    &knocked,
                    rebate,
                    XSweepBuffers {
                        out: &mut scratch.y1,
                        lower: &mut scratch.x_lo,
                        diagonal: &mut scratch.x_di,
                        upper: &mut scratch.x_up,
                        rhs: &mut scratch.x_b,
                        solution: &mut scratch.x_sol,
                        factors: &mut scratch.x_tri,
                        reuse: reuse_factors,
                    },
                );
                for k in 0..n {
                    scratch.rhs2[k] = scratch.y1[k] - th * h * scratch.a2[k];
                }
                Self::sweep_v_into(
                    &scratch.rhs2,
                    &g,
                    p,
                    (rate, h, th),
                    (bc_low, bc_high, &knocked, rebate),
                    VSweepBuffers {
                        out: &mut scratch.y2,
                        lower: &mut scratch.v_lo,
                        diagonal: &mut scratch.v_di,
                        upper: &mut scratch.v_up,
                        factors: &mut scratch.v_tri,
                    },
                    reuse_factors,
                );

                match scheme {
                    AdiScheme::Douglas => u_tilde.copy_from_slice(&scratch.y2),
                    _ => {
                        Self::apply_into(
                            &scratch.y2,
                            &g,
                            p,
                            (rate, div),
                            (&mut scratch.a0_y2, &mut scratch.a1_y2, &mut scratch.a2_y2),
                        );
                        match scheme {
                            AdiScheme::CraigSneyd => {
                                for k in 0..n {
                                    let y0_tilde = scratch.y0[k]
                                        + h * 0.5 * (scratch.a0_y2[k] - scratch.a0[k]);
                                    scratch.r1[k] = y0_tilde - th * h * scratch.a1[k];
                                }
                            }
                            AdiScheme::ModifiedCraigSneyd => {
                                for k in 0..n {
                                    let dl = (scratch.a0_y2[k] - scratch.a0[k])
                                        + (scratch.a1_y2[k] - scratch.a1[k])
                                        + (scratch.a2_y2[k] - scratch.a2[k]);
                                    let y0_hat = scratch.y0[k]
                                        + th * h * (scratch.a0_y2[k] - scratch.a0[k])
                                        + (T::from_f64(0.5) - th) * h * dl;
                                    scratch.r1[k] = y0_hat - th * h * scratch.a1[k];
                                }
                            }
                            AdiScheme::HundsdorferVerwer => {
                                for k in 0..n {
                                    let dl = (scratch.a0_y2[k] - scratch.a0[k])
                                        + (scratch.a1_y2[k] - scratch.a1[k])
                                        + (scratch.a2_y2[k] - scratch.a2[k]);
                                    let y0_tilde = scratch.y0[k] + h * 0.5 * dl;
                                    scratch.r1[k] = y0_tilde - th * h * scratch.a1_y2[k];
                                }
                            }
                            AdiScheme::Douglas => unreachable!(),
                        }
                        Self::sweep_x_into(
                            &scratch.r1,
                            &g,
                            (rate, div, h, th),
                            (bc_low, bc_high),
                            &knocked,
                            rebate,
                            XSweepBuffers {
                                out: &mut scratch.y1,
                                lower: &mut scratch.x_lo,
                                diagonal: &mut scratch.x_di,
                                upper: &mut scratch.x_up,
                                rhs: &mut scratch.x_b,
                                solution: &mut scratch.x_sol,
                                factors: &mut scratch.x_tri,
                                reuse: true,
                            },
                        );
                        match scheme {
                            AdiScheme::HundsdorferVerwer => {
                                for k in 0..n {
                                    scratch.r2[k] = scratch.y1[k] - th * h * scratch.a2_y2[k];
                                }
                            }
                            AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                                for k in 0..n {
                                    scratch.r2[k] = scratch.y1[k] - th * h * scratch.a2[k];
                                }
                            }
                            AdiScheme::Douglas => unreachable!(),
                        }
                        Self::sweep_v_into(
                            &scratch.r2,
                            &g,
                            p,
                            (rate, h, th),
                            (bc_low, bc_high, &knocked, rebate),
                            VSweepBuffers {
                                out: &mut u_tilde,
                                lower: &mut scratch.v_lo,
                                diagonal: &mut scratch.v_di,
                                upper: &mut scratch.v_up,
                                factors: &mut scratch.v_tri,
                            },
                            true,
                        );
                    }
                }

                // Pointwise Ikonen–Toivanen complementarity projection:
                //   u^{n+1} - u_tilde = h * (lambda^{n+1} - lambda_prev)
                //   u^{n+1} >= Phi,  lambda^{n+1} >= 0,  lambda^{n+1} * (u^{n+1} - Phi) = 0.
                step_defect = 0.0;
                for j in 0..nv {
                    u[j] = bc_low;
                    lambda[j] = T::zero();
                    u[(nx - 1) * nv + j] = bc_high;
                    lambda[(nx - 1) * nv + j] = T::zero();
                }
                for (i, &phi) in intrinsic.iter().enumerate().take(nx - 1).skip(1) {
                    for j in 0..nv {
                        let k = i * nv + j;
                        let old_l = lam_prev[k];
                        let ut = u_tilde[k];
                        let cand = old_l + (phi - ut) / h;
                        if cand.val() > 0.0 {
                            lambda[k] = cand;
                            u[k] = phi;
                        } else {
                            lambda[k] = T::zero();
                            u[k] = (ut - h * old_l).max_val(phi);
                        }
                        let defect = (u[k].val() - ut.val()).abs();
                        if defect > step_defect {
                            step_defect = defect;
                        }
                    }
                }
                if step_defect <= tol {
                    break;
                }
            }
            last_splitting_defect = step_defect;
        }

        let mut min_lambda = f64::INFINITY;
        let mut max_lambda = 0.0_f64;
        let mut max_obstacle_violation = 0.0_f64;
        let mut max_complementarity_residual = 0.0_f64;
        for (i, &phi) in intrinsic.iter().enumerate().take(nx) {
            let phi_v = phi.val();
            for j in 0..nv {
                let k = i * nv + j;
                let uv = u[k].val();
                let lv = lambda[k].val();
                if !u[k].all_lanes_finite() || !lambda[k].all_lanes_finite() {
                    return Err(crate::PdeError::SolverFailed(
                        "non-finite American Heston LCP state",
                    ));
                }
                min_lambda = min_lambda.min(lv);
                max_lambda = max_lambda.max(lv);
                max_obstacle_violation = max_obstacle_violation.max((phi_v - uv).max(0.0));
                max_complementarity_residual =
                    max_complementarity_residual.max((lv * (uv - phi_v)).abs());
            }
        }

        let x = spot.ln();
        let ix =
            g.x.nodes
                .partition_point(|&nd| nd < x.val())
                .clamp(1, nx - 2);
        let jv =
            g.v.nodes
                .partition_point(|&nd| nd < p.v0.val())
                .clamp(1, nv - 2);

        let xm = T::from_f64(g.x.nodes[ix - 1]);
        let x0 = T::from_f64(g.x.nodes[ix]);
        let xp = T::from_f64(g.x.nodes[ix + 1]);
        let lx_m = (x - x0) * (x - xp) / ((xm - x0) * (xm - xp));
        let lx_0 = (x - xm) * (x - xp) / ((x0 - xm) * (x0 - xp));
        let lx_p = (x - xm) * (x - x0) / ((xp - xm) * (xp - x0));

        let mut xv = [T::zero(); 3];
        for (q, xv_q) in xv.iter_mut().enumerate() {
            let jj = jv + q - 1;
            *xv_q = lx_m * u[(ix - 1) * nv + jj]
                + lx_0 * u[ix * nv + jj]
                + lx_p * u[(ix + 1) * nv + jj];
        }
        let vm = T::from_f64(g.v.nodes[jv - 1]);
        let v0 = T::from_f64(g.v.nodes[jv]);
        let vp = T::from_f64(g.v.nodes[jv + 1]);
        let lv_m = (p.v0 - v0) * (p.v0 - vp) / ((vm - v0) * (vm - vp));
        let lv_0 = (p.v0 - vm) * (p.v0 - vp) / ((v0 - vm) * (v0 - vp));
        let lv_p = (p.v0 - vm) * (p.v0 - v0) / ((vp - vm) * (vp - v0));
        let val = lv_m * xv[0] + lv_0 * xv[1] + lv_p * xv[2];
        let price = val.max_val(spot_intrinsic);
        if !price.all_lanes_finite() {
            return Err(crate::PdeError::SolverFailed(
                "non-finite American Heston price",
            ));
        }
        Ok(AmericanHestonLcpReport {
            price,
            min_lambda,
            max_lambda,
            max_obstacle_violation,
            max_complementarity_residual,
            max_splitting_defect: last_splitting_defect,
        })
    }
}
