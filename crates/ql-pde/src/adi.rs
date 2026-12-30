use crate::grid2d::{cir_rates, monotone_rates};
use ql_ad::Real;
use ql_math::checked_small_solve;
use ql_math::ou_moments::{decay_moment2, decay_ratio, integrated_decay_square};
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AdiScheme {
    Douglas,
    CraigSneyd,
    ModifiedCraigSneyd,
    HundsdorferVerwer,
}

// Convection-diffusion setting from Haentjens and in ’t Hout, §§3–4.
pub(crate) fn hundsdorfer_verwer_theta() -> f64 {
    0.5 + 3.0_f64.sqrt() / 6.
}

/// Heston ADI on a strike-centered log-stock grid. The focus scales with
/// total volatility and the variance range includes CIR excursions. As a vanilla valuation
/// approaches the boundary, a smooth weight based on carry and expected
/// integrated variance blends in the European COS price. At high integrated
/// variance the continuation can cover the entire grid. American grids
/// extend past spot to retain the computed early-exercise premium.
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

pub(crate) fn intrinsic<T: Real>(spot: T, strike: T, is_call: bool) -> T {
    (if is_call {
        spot - strike
    } else {
        strike - spot
    })
    .max_val(T::zero())
}

// A fixed barrier breaks strike homogeneity. Integrate the kink against a
// triangular density so that the terminal grid retains strike curvature.
pub(crate) fn barrier_cell_payoff<T: Real>(spot: T, strike: T, is_call: bool, width: f64) -> T {
    smoothed_payoff(spot, strike, is_call, T::from_f64(width))
}

fn smoothed_payoff<T: Real>(spot: T, strike: T, is_call: bool, width: T) -> T {
    let d = if is_call {
        spot - strike
    } else {
        strike - spot
    };
    if d.val().abs() >= width.val() {
        d.max_val(T::zero())
    } else if d.val() >= 0. {
        let y = T::one() - d / width;
        d + y * y * y * (width / 6.)
    } else {
        let y = T::one() + d / width;
        y * y * y * (width / 6.)
    }
}

fn absorbing_boundary<T: Real>(p: &HestonParams<T>) -> bool {
    p.theta.val() == 0. || p.kappa.val() == 0.
}

pub(crate) fn deterministic_hit_time<T: Real>(
    spot: T,
    carry: T,
    expiry: T,
    lower: Option<f64>,
    upper: Option<f64>,
) -> Option<T> {
    if lower.is_some_and(|b| spot.val() <= b) || upper.is_some_and(|b| spot.val() >= b) {
        return Some(T::zero());
    }
    let up = carry.val() > 0.;
    let wall = if up { upper? } else { lower? };
    let terminal = spot.val() * (carry.val() * expiry.val()).exp();
    if carry.val() == 0. || (up && terminal < wall) || (!up && terminal > wall) {
        return None;
    }
    // Compare cash levels above to preserve a touch exactly at expiry.
    let gap = if (spot.val() - wall).abs() < 0.5 * wall {
        -((spot - wall) / wall).ln_1p()
    } else {
        T::from_f64(wall.ln()) - spot.ln()
    };
    Some(gap / carry)
}

pub(crate) fn deterministic_vanilla<T: Real>(
    (spot, strike, rate, div, expiry): (T, T, T, T, T),
    is_call: bool,
    american: bool,
) -> T {
    if american {
        ql_instruments::american::deterministic_american_price(
            spot, strike, rate, div, expiry, is_call,
        )
    } else {
        ql_vol::black_scholes_price(spot, strike, T::zero(), expiry, rate, div, is_call)
    }
}

// Vanilla homogeneity lets the grid stay fixed under a strike bump:
// V(S, K) = a V(S/a, K/a) with a = K / primal(K).
pub(crate) fn strike_units<T: Real>(spot: T, strike: T) -> (T, T, T) {
    if strike.has_nonzero_derivative_lanes() && strike.val() > 0. {
        let unit = strike / strike.val();
        (spot / unit, T::from_f64(strike.val()), unit)
    } else {
        (spot, strike, T::one())
    }
}

// Both meshes move with the model. Keep the nodes and mixed-derivative
// weights active so a calibration bump differentiates the complete price.
struct AdiGrid<T> {
    x: Vec<T>,
    v: Vec<T>,
    dx: Vec<[T; 3]>,
    dv: Vec<[T; 3]>,
    stock_steps: Vec<[T; 2]>,
}

impl<T: Real> AdiGrid<T> {
    fn new(x: Vec<T>, v: Vec<T>) -> Self {
        let derivative = |nodes: &[T]| {
            let mut rows = vec![[T::zero(); 3]; nodes.len()];
            for j in 1..nodes.len() - 1 {
                let hm = nodes[j] - nodes[j - 1];
                let hp = nodes[j + 1] - nodes[j];
                rows[j] = [
                    -hp / (hm * (hm + hp)),
                    (hp - hm) / (hp * hm),
                    hm / (hp * (hm + hp)),
                ];
            }
            rows
        };
        let stock_steps = x
            .windows(3)
            .map(|w| [-(w[0] - w[1]).exp_m1(), (w[2] - w[1]).exp_m1()])
            .collect();
        Self {
            stock_steps,
            dx: derivative(&x),
            dv: derivative(&v),
            x,
            v,
        }
    }

    fn mesh(n: usize, low: T, high: T, focus: T, scale: T) -> Vec<T> {
        let n = n.max(3);
        // Arguments are nonnegative, so no subtraction of nearly equal terms.
        let asinh = |x: T| (x + ql_math::scaled_math::hypot(x, T::one())).ln();
        let a = -asinh((focus - low) / scale);
        let b = asinh((high - focus) / scale);
        let mut nodes = Vec::with_capacity(n);
        nodes.push(low);
        for i in 1..n - 1 {
            let z = a + (b - a) * i as f64 / (n - 1) as f64;
            nodes.push(focus + scale * z.sinh());
        }
        nodes.push(high);
        nodes
    }
}

// Reuse the same directional rows in the explicit and implicit substeps.
struct AdiRows<T> {
    stock: Vec<[T; 3]>,
    cir: Vec<[T; 3]>,
    cross: Vec<T>,
}

struct AdiScratch<T: Real> {
    old: Vec<T>,
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    y0: Vec<T>,
    rhs: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
    a0_y2: Vec<T>,
    a1_y2: Vec<T>,
    a2_y2: Vec<T>,
    x: AdiFactors<T>,
    v: AdiFactors<T>,
    x_sol: Vec<T>,
    rows: AdiRows<T>,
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
            rhs: vec![T::zero(); n],
            y1: vec![T::zero(); n],
            y2: vec![T::zero(); n],
            a0_y2: vec![T::zero(); n],
            a1_y2: vec![T::zero(); n],
            a2_y2: vec![T::zero(); n],
            x: AdiFactors::new(n),
            v: AdiFactors::new(nv),
            x_sol: vec![T::zero(); nx],
            rows: AdiRows {
                stock: vec![[T::zero(); 3]; n],
                cir: vec![[T::zero(); 3]; nv],
                cross: vec![T::zero(); nv],
            },
        }
    }

    // The forward HHW operator changes only the spot variance. The
    // variance process and mixed derivative retain the CIR state.
    fn prepare(
        &mut self,
        g: &AdiGrid<T>,
        p: &HestonParams<T>,
        rate: T,
        div: T,
        z: T,
        variance: impl Fn(T) -> T,
    ) {
        let nx = g.x.len();
        let nv = g.v.len();
        let drift = rate - div;
        let half_rate = rate * 0.5;
        let cross = p.rho * p.sigma_v;
        for j in 0..nv {
            let v = variance(g.v[j]);
            self.rows.cross[j] = cross * g.v[j];
            self.x.factor(j * nx, nx, |i| {
                if i == 0 || i + 1 == nx {
                    return (T::zero(), T::one(), T::zero());
                }
                // Relative stock increments reproduce the forward exactly
                // in the spatial operator, including at zero variance.
                let [hm, hp] = g.stock_steps[i - 1];
                let (l, u) = monotone_rates(drift, v, hm, hp);
                let d = -(l + u) - half_rate;
                self.rows.stock[i * nv + j] = [l, d, u];
                (-z * l, T::one() - z * d, -z * u)
            });
        }
        self.v.factor(0, nv, |j| {
            let (l, u) = cir_rates(&g.v, j, p.kappa, p.theta, p.sigma_v);
            let d = -(l + u) - half_rate;
            self.rows.cir[j] = [l, d, u];
            (-z * l, T::one() - z * d, -z * u)
        });
    }

    fn sweep_x(&mut self, nv: usize, (low, high): (T, T)) {
        let nx = self.x_sol.len();
        for j in 0..nv {
            self.x_sol[0] = low;
            self.x_sol[nx - 1] = high;
            for i in 1..nx - 1 {
                self.x_sol[i] = self.rhs[i * nv + j];
            }
            self.x.solve(j * nx, &mut self.x_sol);
            for i in 0..nx {
                self.y1[i * nv + j] = self.x_sol[i];
            }
        }
    }
}

// One Thomas factorization per variance slice for X and one shared by
// every interior spot row for V.
struct AdiFactors<T> {
    lower: Vec<T>,
    diagonal: Vec<T>,
    upper: Vec<T>,
}

impl<T: Real> AdiFactors<T> {
    fn new(n: usize) -> Self {
        Self {
            lower: vec![T::zero(); n],
            diagonal: vec![T::zero(); n],
            upper: vec![T::zero(); n],
        }
    }

    fn factor(&mut self, offset: usize, n: usize, mut row: impl FnMut(usize) -> (T, T, T)) {
        for i in 0..n {
            let k = offset + i;
            let (lo, di, up) = row(i);
            self.lower[k] = lo;
            self.diagonal[k] = if i == 0 {
                di
            } else {
                di - lo * self.upper[k - 1]
            };
            self.upper[k] = if i + 1 == n {
                T::zero()
            } else {
                up / self.diagonal[k]
            };
        }
    }

    fn solve(&self, offset: usize, rhs: &mut [T]) {
        rhs[0] /= self.diagonal[offset];
        for i in 1..rhs.len() {
            let k = offset + i;
            rhs[i] = (rhs[i] - self.lower[k] * rhs[i - 1]) / self.diagonal[k];
        }
        for i in (0..rhs.len() - 1).rev() {
            rhs[i] -= self.upper[offset + i] * rhs[i + 1];
        }
    }

    fn sweep_v(&self, rhs: &[T], out: &mut [T], (low, high): (T, T)) {
        let nv = self.diagonal.len();
        let last = out.len() - nv;
        out[..nv].fill(low);
        out[last..].fill(high);
        for (src, row) in rhs[nv..last]
            .chunks_exact(nv)
            .zip(out[nv..last].chunks_exact_mut(nv))
        {
            row.copy_from_slice(src);
            self.solve(0, row);
        }
    }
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
            (spot, strike, rate, div, expiry),
            AdiClaim::vanilla(is_call, false),
            T::from_f64(self.theta),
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
            (spot, strike, rate, div, expiry),
            AdiClaim::vanilla(is_call, true),
            T::from_f64(self.theta),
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
        self.barrier_value(
            p,
            (spot, strike),
            (lower_barrier, upper_barrier, rebate),
            (rate, div, expiry),
            is_call,
            false,
        )
    }

    /// Price a barrier option with the barrier as the ADI grid boundary.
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
        use ql_instruments::BarrierType::*;
        let barrier = option.barrier;
        let (lower, upper) = match option.barrier_type {
            UpAndIn | UpAndOut => (None, Some(barrier)),
            DownAndIn | DownAndOut => (Some(barrier), None),
        };
        self.barrier_value(
            p,
            (spot, T::from_f64(option.strike)),
            (lower, upper, T::from_f64(option.rebate)),
            (rate, div, expiry),
            option.option_type.is_call(),
            matches!(option.barrier_type, UpAndIn | DownAndIn),
        )
    }

    fn barrier_value<T: Real>(
        &self,
        p: &HestonParams<T>,
        levels: (T, T),
        barriers: (Option<f64>, Option<f64>, T),
        market: (T, T, T),
        is_call: bool,
        knock_in: bool,
    ) -> T {
        let (spot, strike) = levels;
        let (lower, upper, rebate) = barriers;
        let (rate, div, expiry) = market;
        let vanilla = || self.price_european(p, spot, strike, rate, div, expiry, is_call);
        if lower.is_some_and(|b| spot.val() <= b) || upper.is_some_and(|b| spot.val() >= b) {
            return if knock_in { vanilla() } else { rebate };
        }
        if lower.is_none() && upper.is_none() {
            return vanilla();
        }
        let solve = |hit, survived| {
            let claim = AdiClaim {
                lower,
                upper,
                hit,
                terminal_rebate: survived,
                ..AdiClaim::vanilla(is_call, false)
            };
            self.solve(
                p,
                (spot, strike, rate, div, expiry),
                claim,
                T::from_f64(self.theta),
            )
        };
        // The barrier and vanilla meshes differ. Bound the zero-rebate leg
        // once for both sides of parity, including at a remote barrier.
        let vanilla = vanilla();
        let out = solve(0., None);
        if !vanilla.all_lanes_finite() || !out.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let out = out.max_val(T::zero()).min_val(vanilla);
        let leg = if knock_in { vanilla - out } else { out };
        if rebate.val() == 0. && !rebate.has_nonzero_derivative_lanes() {
            return leg;
        }
        // Keep the hit/survival rebate linear even if the option leg was clipped.
        let cash = if knock_in {
            solve(0., Some(1.))
        } else {
            solve(1., Some(0.))
        };
        leg + rebate * cash
    }

    fn apply_into<T: Real>(
        u: &[T],
        g: &AdiGrid<T>,
        rows: &AdiRows<T>,
        parts: (&mut [T], &mut [T], &mut [T]),
    ) {
        let (a0, a1, a2) = parts;
        let nx = g.x.len();
        let nv = g.v.len();
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());
        for i in 1..nx - 1 {
            let xa = g.dx[i];
            for j in 0..nv {
                let id = i * nv + j;
                let [l, d, h] = rows.stock[id];
                a1[id] = l * u[id - nv] + d * u[id] + h * u[id + nv];
                let [l, d, h] = rows.cir[j];
                a2[id] = l * u[id - 1] + d * u[id] + h * u[id + 1];
                if j > 0 && j < nv - 1 {
                    let va = g.dv[j];
                    let cross_scale = rows.cross[j];
                    for (di, wx) in xa.iter().enumerate() {
                        for (dj, wv) in va.iter().enumerate() {
                            a0[id] += cross_scale * (*wx * *wv) * u[(i + di - 1) * nv + j + dj - 1];
                        }
                    }
                }
            }
        }
    }

    fn adi_step<T: Real>(
        scratch: &mut AdiScratch<T>,
        g: &AdiGrid<T>,
        step: (T, T, AdiScheme),
        boundaries: (T, T),
        multiplier: Option<&[T]>,
        u: &mut [T],
    ) {
        let (h, th, scheme) = step;
        let nv = g.v.len();
        for k in 0..u.len() {
            let sum = scratch.a0[k] + scratch.a1[k] + scratch.a2[k];
            let rhs = multiplier.map_or(sum, |lambda| sum + lambda[k]);
            scratch.y0[k] = scratch.old[k] + h * rhs;
            scratch.rhs[k] = scratch.y0[k] - th * h * scratch.a1[k];
        }
        scratch.sweep_x(nv, boundaries);
        for k in 0..u.len() {
            scratch.rhs[k] = scratch.y1[k] - th * h * scratch.a2[k];
        }
        scratch.v.sweep_v(&scratch.rhs, &mut scratch.y2, boundaries);

        match scheme {
            AdiScheme::Douglas => u.copy_from_slice(&scratch.y2),
            _ => {
                Self::apply_into(
                    &scratch.y2,
                    g,
                    &scratch.rows,
                    (&mut scratch.a0_y2, &mut scratch.a1_y2, &mut scratch.a2_y2),
                );
                match scheme {
                    AdiScheme::CraigSneyd => {
                        for k in 0..u.len() {
                            let y0_tilde =
                                scratch.y0[k] + h * 0.5 * (scratch.a0_y2[k] - scratch.a0[k]);
                            scratch.rhs[k] = y0_tilde - th * h * scratch.a1[k];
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
                            scratch.rhs[k] = y0_hat - th * h * scratch.a1[k];
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..u.len() {
                            let dl = (scratch.a0_y2[k] - scratch.a0[k])
                                + (scratch.a1_y2[k] - scratch.a1[k])
                                + (scratch.a2_y2[k] - scratch.a2[k]);
                            let y0_tilde = scratch.y0[k] + h * 0.5 * dl;
                            scratch.rhs[k] = y0_tilde - th * h * scratch.a1_y2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                scratch.sweep_x(nv, boundaries);
                let a2 = if scheme == AdiScheme::HundsdorferVerwer {
                    &scratch.a2_y2
                } else {
                    &scratch.a2
                };
                for (k, &a) in a2.iter().enumerate() {
                    scratch.rhs[k] = scratch.y1[k] - th * h * a;
                }
                scratch.v.sweep_v(&scratch.rhs, u, boundaries);
            }
        }
    }

    // Blend over one log unit before the ±3 boundary. Allow room for
    // drift and two standard deviations of the expected integrated variance.
    // The European value and deterministic exercise value are lower bounds
    // on American continuation, exact when early exercise is never optimal.
    fn continuation<T: Real>(
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
        american: bool,
    ) -> Result<(T, T, bool), crate::PdeError> {
        let (spot, strike, rate, div, expiry) = market;
        let (_, _, iv) = ql_models::HestonQeMoments::new(p.kappa, expiry).evaluate(p.v0, p.theta);
        let carry = (rate - div) * expiry;
        let radius2 = iv * 4. + carry * carry;
        let radius = if radius2.val() > 0. {
            radius2.sqrt() + iv * 0.5
        } else {
            T::zero()
        };
        let center = T::from_f64(2.5) - radius;
        let m = spot.ln() - strike.ln();
        // Signed distances keep the overlap differentiable at the strike.
        let up = m.smooth_heaviside_c2(center, 0.5);
        let down = (-m).smooth_heaviside_c2(center, 0.5);
        let weight = up + down * (T::one() - up);
        if weight.val() <= 0. {
            return Ok((T::zero(), T::zero(), false));
        }
        // A wide COS expansion avoids oscillatory Fourier quadrature in
        // short-dated wings where the option is almost worthless.
        let european = ql_models::CosHestonEngine {
            n_terms: 1024,
            ..Default::default()
        }
        .price(p, spot, strike, rate, div, expiry, is_call);
        let floor = deterministic_vanilla(market, is_call, american);
        if !european.all_lanes_finite() || !floor.all_lanes_finite() {
            return Err(crate::PdeError::SolverFailed(
                "Heston analytic continuation failed",
            ));
        }
        let exercise_premium = american
            && if is_call {
                rate.val() < 0. || div.val() > 0.
            } else {
                rate.val() > 0. || div.val() < 0.
            };
        Ok((weight, european.max_val(floor), exercise_premium))
    }

    // Put each Dirichlet barrier at the actual mesh edge. Extend the free
    // sides for remote American exercise and keep valuation points interior.
    fn bounded_grid<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        claim: AdiClaim,
    ) -> Result<(AdiGrid<T>, T), crate::PdeError> {
        let (spot, strike, rate, div, expiry) = market;
        if !self.valid_work() {
            return Err(crate::PdeError::InvalidGrid);
        }
        let k = p.kappa * expiry;
        let avg = ql_math::ou_moments::mean_reverting_average(p.v0, p.theta, k);
        // Include both the initial variance and the reachable long-run level.
        // The noncentral chi-square transition has scale spread / 4.
        let reachable = p.v0 - p.theta * (-k).exp_m1();
        let spread = p.sigma_v * p.sigma_v * expiry * decay_ratio(k);
        let vmax = (reachable + spread) * 4. + 0.6;
        if !vmax.all_lanes_finite() {
            return Err(crate::PdeError::SolverFailed(
                "non-finite Heston variance range",
            ));
        }
        // Concentrate near zero on the CIR scale, capped smoothly at 1%.
        let variance_focus = spread / (spread * 100. + 4.) + f64::EPSILON;
        let v = AdiGrid::mesh(
            self.nv,
            T::zero(),
            vmax,
            T::zero(),
            ql_math::scaled_math::hypot(reachable, variance_focus) * 0.25,
        );
        // Shift from spot to forward coordinates as carry travels one to
        // sqrt(3) diffusion widths. Keep fixed barriers and an exercise
        // layer at the strike in spot coordinates.
        let drift = rate - div;
        let travel = drift * drift * expiry;
        let shift_weight =
            if claim.lower.is_none() && claim.upper.is_none() && travel.val() > avg.val() {
                (travel / (travel + avg)).smooth_heaviside_c2(T::from_f64(0.625), 0.125)
            } else {
                T::zero()
            };
        let exercise_layer = claim.american
            && if claim.is_call {
                drift.val() < 0.
            } else {
                drift.val() > 0.
            };
        let shift = if exercise_layer {
            T::zero()
        } else {
            drift * shift_weight
        };
        let log_k = strike.val().ln();
        let log_s = spot.val().ln() + shift.val() * expiry.val();
        let low = claim.lower.map_or((log_k - 3.).min(log_s - 1.), f64::ln);
        let high = claim.upper.map_or((log_k + 3.).max(log_s + 1.), f64::ln);
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err(crate::PdeError::InvalidGrid);
        }
        // Smooth maximum with the first variance cell keeps the mesh open
        // at the absorbing boundary. The log-stock focus approaches 0.4 at
        // long horizons and scales with total volatility near expiry.
        let level = ql_math::scaled_math::hypot(avg * avg, v[1] * v[1]).sqrt();
        let variance = level * expiry;
        let focus_width =
            ((variance + 1e-16) / (variance / 0.4_f64.powi(2) + 1. / 1.5_f64.powi(2))).sqrt();
        let c = if exercise_layer && shift_weight.val() > 0. {
            // Balance drift against half the variance in a narrow exercise layer.
            let layer = ql_math::scaled_math::hypot(level * 0.5 / drift, T::from_f64(1e-8));
            focus_width * (T::one() - shift_weight) + layer * shift_weight
        } else {
            focus_width
        };
        let x = AdiGrid::mesh(
            self.nx,
            T::from_f64(low),
            T::from_f64(high),
            T::from_f64(log_k.clamp(low, high)),
            c,
        );
        Ok((AdiGrid::new(x, v), shift))
    }

    fn blend_continuation<T: Real>(inner: T, (weight, outer, keep_premium): (T, T, bool)) -> T {
        if weight.val() == 0. || (keep_premium && inner.val() >= outer.val()) {
            inner
        } else {
            inner + weight * (outer - inner)
        }
    }

    fn interpolate<T: Real>(
        g: &AdiGrid<T>,
        u: &[T],
        initial_var: T,
        spot: T,
        zero_variance_value: Option<T>,
    ) -> T {
        let nx = g.x.len();
        let nv = g.v.len();
        let log_spot = spot.val().ln();
        let ix =
            g.x.partition_point(|&nd| nd.val() < log_spot)
                .clamp(1, nx - 2);
        let jv =
            g.v.partition_point(|&nd| nd.val() < initial_var.val())
                .clamp(1, nv - 2);

        // Relative stock avoids squaring cash units in the interpolation.
        let x = spot / g.x[ix].exp() - 1.;
        let [hm, xp] = g.stock_steps[ix - 1];
        let xm = -hm;
        let lx_m = x * (x - xp) / (xm * (xm - xp));
        let lx_0 = (x - xm) * (x - xp) / (xm * xp);
        let lx_p = (x - xm) * x / ((xp - xm) * xp);

        let mut xv = [T::zero(); 3];
        for (q, xv_q) in xv.iter_mut().enumerate() {
            let jj = jv + q - 1;
            *xv_q = lx_m * u[(ix - 1) * nv + jj]
                + lx_0 * u[ix * nv + jj]
                + lx_p * u[(ix + 1) * nv + jj];
        }
        // Interpolate through the exact absorbing boundary so an active
        // initial variance keeps both its primal and its one-sided tangent.
        let vm = if let Some(value) = zero_variance_value {
            debug_assert_eq!(jv, 1);
            xv[0] = value;
            T::zero()
        } else {
            g.v[jv - 1]
        };
        let v0 = g.v[jv];
        let vp = g.v[jv + 1];
        let lv_m = (initial_var - v0) * (initial_var - vp) / ((vm - v0) * (vm - vp));
        let lv_0 = (initial_var - vm) * (initial_var - vp) / ((v0 - vm) * (v0 - vp));
        let lv_p = (initial_var - vm) * (initial_var - v0) / ((vp - vm) * (vp - v0));
        lv_m * xv[0] + lv_0 * xv[1] + lv_p * xv[2]
    }

    fn solve<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        claim: AdiClaim,
        theta: T,
    ) -> T {
        self.run(p, market, claim, theta)
            .map_or_else(|_| T::from_f64(f64::NAN), |report| report.price)
    }

    fn run<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        claim: AdiClaim,
        theta: T,
    ) -> Result<AmericanHestonLcpReport<T>, crate::PdeError> {
        let (spot, strike, rate, div, expiry) = market;
        let input = [
            spot, strike, rate, div, expiry, p.v0, p.kappa, p.theta, p.sigma_v, p.rho, theta,
        ];
        let mut active = (0..input.len()).filter(|&i| input[i].shares_recorded_node(&input[i]));
        match (active.next(), active.next()) {
            (Some(i), None) if !T::has_nested_derivatives() => self.recorded(claim, input, [i]),
            (Some(_), Some(_)) if !T::has_nested_derivatives() => {
                self.recorded(claim, input, std::array::from_fn::<_, 11, _>(|i| i))
            }
            _ => self.rollback(claim, input),
        }
    }

    // A live mesh would record the whole time history. Store only its
    // derivatives with respect to the model and contract inputs.
    fn recorded<T: Real, const N: usize>(
        &self,
        claim: AdiClaim,
        input: [T; 11],
        positions: [usize; N],
    ) -> Result<AmericanHestonLcpReport<T>, crate::PdeError> {
        use ql_ad::{Dual, Dual2, ScaledJetCoeff as Wide};
        let args = positions.map(|i| input[i]);
        if T::needs_second_order() {
            let mut seed = input.map(|v| Dual2::<N>::from_value(v.val()));
            for (j, i) in positions.into_iter().enumerate() {
                if input[i].has_nonzero_derivative_lanes() {
                    seed[i] = Dual2::variable(input[i].val(), j);
                }
            }
            let report = self.rollback(claim, seed)?;
            let p = report.price;
            let price = T::lift_jet2_fn(
                &args,
                p.val,
                |i| Wide::from_f64(p.d1[i]),
                |i, j| Wide::from_f64(p.d2[i][j]),
            );
            Ok(report.with_price(price))
        } else {
            let mut seed = input.map(|v| Dual::<N>::from_value(v.val()));
            for (j, i) in positions.into_iter().enumerate() {
                if input[i].has_nonzero_derivative_lanes() {
                    seed[i] = Dual::variable(input[i].val(), j);
                }
            }
            let report = self.rollback(claim, seed)?;
            let p = report.price;
            let price =
                T::lift_jet2_fn(&args, p.val, |i| Wide::from_f64(p.d[i]), |_, _| Wide::ZERO);
            Ok(report.with_price(price))
        }
    }

    fn rollback<T: Real>(
        &self,
        claim: AdiClaim,
        input: [T; 11],
    ) -> Result<AmericanHestonLcpReport<T>, crate::PdeError> {
        let [
            spot,
            strike,
            rate,
            div,
            expiry,
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
            scheme_theta,
        ] = input;
        let p = &HestonParams {
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
        };
        let market = (spot, strike, rate, div, expiry);
        let AdiClaim {
            lower: lower_barrier,
            upper: upper_barrier,
            terminal_rebate,
            hit,
            is_call,
            american,
            penalty,
        } = claim;
        let rebate = T::from_f64(hit);
        let terminal_rebate = terminal_rebate.map(T::from_f64);
        if expiry.val() == 0. {
            return AmericanHestonLcpReport::plain(
                terminal_rebate.unwrap_or_else(|| intrinsic(spot, strike, is_call)),
            );
        }
        let vanilla = lower_barrier.is_none() && upper_barrier.is_none();
        let boundary = |spot: T, strike: T| {
            if let Some(hit) =
                deterministic_hit_time(spot, rate - div, expiry, lower_barrier, upper_barrier)
            {
                return rebate * (-rate * hit).exp();
            }
            if let Some(cash) = terminal_rebate {
                cash * (-rate * expiry).exp()
            } else {
                deterministic_vanilla((spot, strike, rate, div, expiry), is_call, american)
            }
        };
        if absorbing_boundary(p) && p.v0.val() == 0. && !p.v0.has_nonzero_derivative_lanes() {
            return AmericanHestonLcpReport::plain(boundary(spot, strike));
        }
        let (spot, strike, unit) = if vanilla {
            strike_units(spot, strike)
        } else {
            (spot, strike, T::one())
        };
        let (g, shift) = self.bounded_grid(p, (spot, strike, rate, div, expiry), claim)?;
        let grid_div = div + shift;
        let continuation = if vanilla {
            Self::continuation(p, market, is_call, american)?
        } else {
            (T::zero(), T::zero(), false)
        };
        if penalty.is_none() && continuation.0.val() >= 1. && !continuation.2 {
            return AmericanHestonLcpReport::plain(continuation.1);
        }
        let nx = g.x.len();
        let nv = g.v.len();
        let spot_nodes: Vec<T> = g.x.iter().map(|&x| x.exp()).collect();
        let s_min = spot_nodes[0];
        let s_max = spot_nodes[nx - 1];
        let mut exercise_values = Vec::new();
        let mut lcp = penalty.map(|tol| LcpState::new(nx * nv, tol * strike.val()));
        let mut u = vec![T::zero(); nx * nv];
        for i in 0..nx {
            let s = spot_nodes[i];
            let pay = if (i == 0 && lower_barrier.is_some())
                || (i == nx - 1 && upper_barrier.is_some())
            {
                rebate
            } else if let Some(constant) = terminal_rebate {
                constant
            } else if !vanilla && i > 0 && i + 1 < nx {
                let width =
                    (spot_nodes[i] - spot_nodes[i - 1]).min_val(spot_nodes[i + 1] - spot_nodes[i]);
                smoothed_payoff(s, strike, is_call, width)
            } else {
                intrinsic(s, strike, is_call)
            };
            if american {
                exercise_values.push(pay);
            }
            u[i * nv..(i + 1) * nv].fill(pay);
        }

        let steps = self.nt.max(2);
        let dt = expiry / T::from_f64(steps as f64);
        let mut tau = T::zero();
        let mut scratch = AdiScratch::new(nx, nv);
        for step in 0..=steps {
            let (h, th, scheme) = if step < 2 {
                (dt * 0.5, T::one(), AdiScheme::Douglas)
            } else {
                (dt, scheme_theta, self.scheme)
            };
            tau += h;
            let df_r = (-rate * tau).exp();
            let df_q = (-grid_div * tau).exp();
            if american && shift.val() != 0. {
                let to_spot = (-shift * tau).exp();
                for (pay, &s) in exercise_values.iter_mut().zip(&spot_nodes) {
                    *pay = intrinsic(s * to_spot, strike, is_call);
                }
            }
            let bc_low = if lower_barrier.is_some() {
                rebate
            } else if let Some(constant) = terminal_rebate {
                constant * df_r
            } else if is_call {
                T::zero()
            } else {
                let eur = (strike * df_r - s_min * df_q).max_val(T::zero());
                if american {
                    eur.max_val(exercise_values[0])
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
                    eur.max_val(exercise_values[nx - 1])
                } else {
                    eur
                }
            } else {
                T::zero()
            };

            if step == 0 || step == 2 {
                scratch.prepare(&g, p, rate, grid_div, th * h, |v| v);
            }
            scratch.old.copy_from_slice(&u);
            Self::apply_into(
                &scratch.old,
                &g,
                &scratch.rows,
                (&mut scratch.a0, &mut scratch.a1, &mut scratch.a2),
            );
            let step = (h, th, scheme);
            let edges = (bc_low, bc_high);
            if let Some(state) = &mut lcp {
                state.advance(&mut scratch, &g, step, edges, &exercise_values, &mut u)?;
            } else {
                Self::adi_step(&mut scratch, &g, step, edges, None, &mut u);
                for (row, &ex) in u.chunks_exact_mut(nv).zip(&exercise_values) {
                    for value in row {
                        if !value.all_lanes_finite() {
                            return Err(crate::PdeError::SolverFailed(
                                "non-finite American Heston predictor",
                            ));
                        }
                        *value = value.max_val(ex);
                    }
                }
            }
        }
        let at_zero =
            (absorbing_boundary(p) && p.v0.val() <= g.v[1].val()).then(|| boundary(spot, strike));
        let val = if continuation.0.val() >= 1. && !continuation.2 {
            continuation.1
        } else {
            let target = spot * (shift * expiry).exp();
            let inner = Self::interpolate(&g, &u, p.v0, target, at_zero) * unit;
            Self::blend_continuation(inner, continuation)
        };
        let price = if vanilla && val.all_lanes_finite() {
            val.max_val(deterministic_vanilla(market, is_call, american))
        } else {
            val
        };
        let mut report = AmericanHestonLcpReport::plain(price)?;
        if let Some(state) = lcp {
            state.diagnostics(&mut report, &u, &exercise_values, nv)?;
        }
        Ok(report)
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
    /// Second-order MCS time extrapolation at fixed spatial resolution.
    pub richardson_extrapolated_european_price: T,
}
pub fn solve_inthout_foulon_heston_adi_and_early_exercise<T: Real>(
    s: &IntHoutFoulonHestonAdiSpec<T>,
) -> IntHoutFoulonHestonAdiReport<T> {
    let nt = s.nt.max(4);
    let price = |scheme, theta: T, american, steps| {
        Fd2dHestonEngine {
            nx: s.nx.max(10),
            nv: s.nv.max(8),
            nt: steps,
            theta: theta.val(),
            scheme,
        }
        .solve(
            &s.params,
            (
                s.spot,
                s.strike,
                s.risk_free_rate,
                s.dividend_yield,
                s.expiry,
            ),
            AdiClaim::vanilla(!s.is_put, american),
            theta,
        )
    };
    let d = price(AdiScheme::Douglas, T::from_f64(0.5), false, nt);
    let cs = price(AdiScheme::CraigSneyd, T::from_f64(0.5), false, nt);
    let optimal_mcs_theta =
        T::from_f64(1.0 / 3.0).max_val(s.params.rho.abs() * T::from_f64(2.0 / 3.0));
    let optimal_hv_theta = T::from_f64(hundsdorfer_verwer_theta());
    let m = price(AdiScheme::ModifiedCraigSneyd, optimal_mcs_theta, false, nt);
    let hv = price(AdiScheme::HundsdorferVerwer, optimal_hv_theta, false, nt);
    let am = price(AdiScheme::ModifiedCraigSneyd, optimal_mcs_theta, true, nt);
    let coarse_steps = nt / 2;
    let coarse = price(
        AdiScheme::ModifiedCraigSneyd,
        optimal_mcs_theta,
        false,
        coarse_steps,
    );
    let ratio = nt as f64 / coarse_steps as f64;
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
        richardson_extrapolated_european_price: m + (m - coarse) / (ratio * ratio - 1.),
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
// With x=log(F/K), s=σ√T, z=|x|/s, the time value divided by
// D√(FK)s solves w_a=½w_zz−s²w/8 on 0<a<1. The payoff kink gives
// w_z(0+)=-½. The two sides of the strike share this half-line solve.
fn rannacher_heat<T: Real>(s: &RannacherSinhPdeSpec<T>, sd: T, z: T) -> (T, T, T) {
    let n = s.n_space.max(31);
    let nt = s.n_time.max(8);
    if crate::grid2d::checked_grid_size(nt, n, 1).is_err()
        || std::alloc::Layout::array::<T>(n).is_err()
    {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan, nan);
    }
    let alpha = s.sinh_concentration.max_val(T::from_f64(0.05));
    let span = T::from_f64(8.);
    let one = T::one();
    let zero = T::zero();
    let u = one / alpha;
    let a = (u + u * u / (one + (one + u * u).sqrt())).ln_1p();
    let grid = (0..n)
        .map(|i| {
            let f = i as f64 / (n - 1) as f64;
            span * (alpha * (a * f).sinh())
        })
        .collect::<Vec<_>>();
    let h = 0.5 / nt as f64;
    let dx = grid[1] - grid[0];
    let loss = sd * sd * 0.125;
    // The implicit matrix for a half Euler step is also the left
    // side of a full Crank–Nicolson step. Factor it just once.
    let mut op = AdiFactors::new(n);
    op.factor(0, n, |i| {
        if i + 1 == n {
            return (zero, one, zero);
        }
        let (lo, hi) = if i == 0 {
            (zero, one / (dx * dx))
        } else {
            let hm = grid[i] - grid[i - 1];
            let hp = grid[i + 1] - grid[i];
            (one / (hm * (hm + hp)), one / (hp * (hm + hp)))
        };
        (-lo * h, one + (lo + hi + loss) * h, -hi * h)
    });
    let mut w = vec![zero; n];
    let mut old = vec![zero; n];
    // The full-line ghost value differs by 2 sinh(s dx/2)/s. Keeping
    // this curvature term avoids a first-order gamma bias at the kink.
    let y = sd * dx * 0.5;
    let source = if y.val() < 1e-4 {
        (one + y * y / 6.) * (0.5 * h) / dx
    } else {
        y.sinh() / y * (0.5 * h) / dx
    };
    let damp = s.rannacher_steps.min(nt);
    for step in 0..nt + damp {
        let cn = step >= 2 * damp;
        if cn {
            old.copy_from_slice(&w);
        }
        w[0] += source;
        op.solve(0, &mut w);
        if cn {
            for (p, &p0) in w.iter_mut().zip(&old) {
                *p = *p * 2. - p0;
            }
        }
    }

    // Clamped cubic spline. Price, delta and gamma come from the same
    // differentiable interpolant, including at the strike.
    op.factor(0, n, |i| {
        let hm = if i == 0 { zero } else { grid[i] - grid[i - 1] };
        let hp = if i + 1 == n {
            zero
        } else {
            grid[i + 1] - grid[i]
        };
        let left = if i == 0 {
            -one * 0.5
        } else {
            (w[i] - w[i - 1]) / hm
        };
        let right = if i + 1 == n {
            zero
        } else {
            (w[i + 1] - w[i]) / hp
        };
        old[i] = (right - left) * 6.;
        (hm, (hm + hp) * 2., hp)
    });
    op.solve(0, &mut old);
    let j = grid.partition_point(|p| p.val() < z.val()).clamp(1, n - 1);
    let i = j - 1;
    let h = grid[j] - grid[i];
    let b = (z - grid[i]) / h;
    let a = one - b;
    let (mi, mj) = (old[i], old[j]);
    let value = a * w[i] + b * w[j] - a * b * h * h * ((one + a) * mi + (one + b) * mj) / 6.;
    let first = (w[j] - w[i]) / h + h * ((one - a * a * 3.) * mi + (b * b * 3. - one) * mj) / 6.;
    (value, first, a * mi + b * mj)
}

/// European option on a one-sided sinh mesh in standardized log-forward
/// units. Each startup interval is replaced by two backward Euler half steps.
/// A smooth transition to direct heat-kernel quadrature spans two
/// to three standard deviations of log-moneyness or total volatility.
pub fn solve_rannacher_crank_nicolson_sinh_pde<T: Real>(
    s: &RannacherSinhPdeSpec<T>,
) -> RannacherSinhPdeValuation<T> {
    let bs = black_scholes_price(
        s.spot,
        s.strike,
        s.volatility,
        s.expiry,
        s.risk_free_rate,
        s.dividend_yield,
        s.is_call,
    );
    let report = |value: T, delta: T, gamma: T| RannacherSinhPdeValuation {
        pde_price: value,
        analytical_bs_price: bs,
        abs_pricing_error: (value - bs).abs(),
        grid_delta: delta,
        grid_gamma: gamma,
    };
    if s.expiry.val() <= 0.
        || s.volatility.val() <= 0.
        || s.spot.val() <= 0.
        || s.strike.val() <= 0.
    {
        let delta = ql_vol::black_scholes_delta(
            s.spot,
            s.strike,
            s.volatility,
            s.expiry,
            s.risk_free_rate,
            s.dividend_yield,
            s.is_call,
        );
        return report(bs, delta, T::zero());
    }
    let sd = s.volatility * s.expiry.sqrt();
    let carry = (s.risk_free_rate - s.dividend_yield) * s.expiry;
    let x = ql_math::scaled_math::forward_log_ratio(s.spot, s.strike, carry);
    let sign = if x.val() >= 0. { 1. } else { -1. };
    let dq = (-s.dividend_yield * s.expiry).exp();
    let z = x * sign / sd;
    let (gap, delta) = if (x.val() >= 0.) == s.is_call {
        let cash = s.strike * (-s.risk_free_rate * s.expiry).exp();
        let gap = if x.val().abs() <= 0.5 {
            cash * x.exp_m1()
        } else {
            s.spot * dq - cash
        };
        (gap * sign, dq * sign)
    } else {
        (T::zero(), T::zero())
    };
    let kernel = || {
        // Integrate the two reflected Gaussian tails together. Shifting
        // their common endpoint to zero avoids cancellation for narrow
        // options. The omitted integral beyond 12 is below 1e-32.
        let d = sd * 0.5 - z;
        let y = d.abs();
        let rule = ql_math::quadrature::gauss_legendre(32);
        let mut sum = T::zero();
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let t = 0.5 * (1. + x);
            let u = 12. * t * t;
            let factor = if d.val() <= 0. {
                -(-sd * u).exp_m1()
            } else {
                T::one() + (-z * (2. * u)).exp()
            };
            sum += (-(y + 0.5 * u) * u).exp() * factor * (12. * t * w);
        }
        let log_pv = if x.val() < 0. {
            s.spot.ln() - s.dividend_yield * s.expiry
        } else {
            s.strike.ln() - s.risk_free_rate * s.expiry
        };
        let log_scale = T::from_f64(0.5 * std::f64::consts::TAU.ln());
        let premium = if d.val() <= 0. {
            (log_pv - log_scale - d * d * 0.5).exp() * sum
        } else {
            log_pv.exp() * (T::one() - d.norm_pdf() * sum)
        };
        let d1 = x / sd + sd * 0.5;
        let gamma =
            (-d1 * d1 * 0.5 - log_scale - s.dividend_yield * s.expiry - s.spot.ln() - sd.ln())
                .exp();
        let slope = if s.is_call {
            dq * d1.norm_cdf()
        } else {
            -dq * (-d1).norm_cdf()
        };
        (premium, slope, gamma)
    };

    if z.val() >= 3. || sd.val() >= 3. {
        let (p, d, g) = kernel();
        return report(gap + p, d, g);
    }
    let (value, first, second) = rannacher_heat(s, sd, z);
    let scale = (-s.dividend_yield * s.expiry - x * 0.5).exp();
    let price = s.spot * (scale * sd * value);
    let slope = delta + scale * (sd * value * 0.5 + first * sign);
    let gamma =
        ql_math::scaled_math::mul_ratio(scale, (second - sd * sd * value * 0.25) / sd, s.spot);
    if z.val() <= 2. && sd.val() <= 2. {
        return report(gap + price, slope, gamma);
    }
    // C² transition over one standard deviation. Include the first
    // and second log-spot derivatives of the weight in the reported risk.
    let (p, d, g) = kernel();
    let inside = |x: T| T::one() - x.smooth_heaviside_c2(T::from_f64(2.5), 0.5);
    let width = inside(sd);
    let weight = width * inside(z);
    let u = (z - 2.).max_val(T::zero());
    let v = u * (T::one() - u);
    let dw = width * v * v * (-30. * sign) / sd;
    let d2w = width * v * (u * 2. - T::one()) * 60. / sd / sd;
    let premium = (price - p) / s.spot;
    report(
        gap + p + weight * (price - p),
        d + weight * (slope - d) + dw * premium,
        g + weight * (gamma - g) + (dw * ((slope - d) * 2. - premium) + d2w * premium) / s.spot,
    )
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
    /// Mean-variance and leading skew approximation, for diagnostics only.
    pub hybrid_total_forward_variance: T,
    pub hundsdorfer_verwer_theta: T,
    pub decoupled_heston_call_price: T,
    pub hhw_adi_call_price: T,
    pub stochastic_rate_corr_uplift: T,
}
// In the T-forward measure F=S/P(t,T) is a martingale. With rho_vr=0
// only its instantaneous variance depends on the bond volatility b(t).
// Roll back both calls on the same grid so only the correlation uplift
// incurs spatial and temporal discretisation error.
fn hhw_adi_uplift<T: Real>(f: T, p: HestonParams<T>, a: T, eta: T, rho: T) -> T {
    let v = ql_math::ou_moments::mean_reverting_average(p.v0.val(), p.theta.val(), p.kappa.val());
    let sd = (v + eta.val().powi(2) * integrated_decay_square(a.val())).sqrt();
    let scale = 2f64.powf(sd.log2().round());
    let feller = 2. * p.kappa.val() * p.theta.val();
    let (nx, nv, nt) = if feller < 0.4 * p.sigma_v.val().powi(2) && p.sigma_v.val() > v.sqrt() {
        (97, 61, 40)
    } else if scale <= 0.25 && p.sigma_v.val() < 2. * scale && f.val().ln().abs() < 1.5 * sd {
        (37, 19, 12)
    } else {
        (65, 37, 24)
    };
    let width = (scale * 10.).min(16.);
    if f.val().ln().abs() >= width {
        return T::zero();
    }
    let vmax = (16. * scale * scale).max(p.v0.val() * 4.);
    let x = crate::SinhGrid1D::mesh(nx, -width, width, 0., 0.4 * scale)
        .into_iter()
        .map(T::from_f64)
        .collect();
    // Resolve the square-root covariance near v=0.
    let v = (0..nv)
        .map(|j| T::from_f64(vmax * (j as f64 / (nv - 1) as f64).powi(3)))
        .collect();
    let g = AdiGrid::new(x, v);
    let zero = T::zero();
    let mut u = vec![zero; nx * nv];
    let mut scratch = AdiScratch::new(nx, nv);
    let mut solve = |corr: T| {
        for (row, &x) in u.chunks_exact_mut(nv).zip(&g.x) {
            row.fill(T::from_f64(x.val().exp_m1().max(0.)));
        }
        let boundaries = (zero, u[u.len() - 1]);
        let dt = 1. / nt as f64;
        let mut tau = 0.;
        for step in 0..=nt {
            let (h, th, scheme) = if step < 2 {
                (dt * 0.5, T::one(), AdiScheme::Douglas)
            } else {
                (
                    dt,
                    T::from_f64(hundsdorfer_verwer_theta()),
                    AdiScheme::HundsdorferVerwer,
                )
            };
            let mid = tau + 0.5 * h;
            let b = eta * mid * decay_ratio(a * mid);
            let bond_var = b * b;
            let cross = corr * b * 2.;
            scratch.prepare(&g, &p, zero, zero, th * h, |v| {
                v + bond_var + cross * v.val().sqrt()
            });
            scratch.old.copy_from_slice(&u);
            Fd2dHestonEngine::apply_into(
                &scratch.old,
                &g,
                &scratch.rows,
                (&mut scratch.a0, &mut scratch.a1, &mut scratch.a2),
            );
            Fd2dHestonEngine::adi_step(
                &mut scratch,
                &g,
                (T::from_f64(h), th, scheme),
                boundaries,
                None,
                &mut u,
            );
            tau += h;
        }
        Fd2dHestonEngine::interpolate(&g, &u, p.v0, f, None)
    };
    solve(rho) - solve(zero)
}

fn hhw_forward_calls<T: Real>(input: [T; 9]) -> (T, T) {
    let [
        f,
        v0,
        kappa_v,
        theta_v,
        xi_v,
        kappa_r,
        eta_r,
        rho_sv,
        rho_sr,
    ] = input;
    let passive_zero = |x: T| x.val() == 0. && !x.has_nonzero_derivative_lanes();
    let zero = T::zero();
    let one = T::one();
    let p = ql_models::HestonHullWhiteParams {
        v0,
        kappa_v,
        theta_v,
        xi_v,
        kappa_r,
        eta_r,
        rho_sv,
        rho_sr: zero,
    };
    let control = ql_models::CosHestonHullWhiteEngine {
        n_terms: 512,
        l_trunc: 16.,
    }
    .price(&p, f, one, zero, zero, one, true);
    if passive_zero(rho_sr)
        || passive_zero(eta_r)
        || (v0.val() == 0. && (theta_v.val() == 0. || kappa_v.val() == 0.))
    {
        return (control, control);
    }
    let var = ql_math::ou_moments::mean_reverting_average(v0, theta_v, kappa_v);
    let base_var = var + eta_r * eta_r * integrated_decay_square(kappa_r);
    let deterministic = || {
        // Integrate the deterministic covariance path with t=u² to
        // resolve an initial square-root singularity.
        let rule = ql_math::quadrature::gauss_legendre(32);
        let mut cov = zero;
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let u = (1. + x) * 0.5;
            let t = u * u;
            let b = eta_r * (1. - t) * decay_ratio(kappa_r * (1. - t));
            let growth = -kappa_v * t;
            let v = v0 * growth.exp() - theta_v * growth.exp_m1();
            cov += b * v.sqrt() * (w * u);
        }
        let sd = (base_var + rho_sr * cov * 2.).sqrt();
        ql_vol::black76_undiscounted(f, one, sd, one, true)
    };
    if passive_zero(xi_v) {
        return (control, deterministic());
    }
    let uplift = |sigma_v| {
        let h = HestonParams {
            v0,
            kappa: kappa_v,
            theta: theta_v,
            sigma_v,
            rho: rho_sv,
        };
        hhw_adi_uplift(f, h, kappa_r, eta_r, rho_sr)
    };
    let mut value = control + uplift(xi_v);
    // Subtract the discretisation error of the deterministic limit
    // near zero, retaining sensitivities to an active vol-of-vol.
    if var.val() > 0. && xi_v.val() < 0.2 * var.val().sqrt() {
        let w = one - (xi_v / var.sqrt()).smooth_heaviside_c2(T::from_f64(0.1), 0.1);
        let base = ql_vol::black76_undiscounted(f, one, base_var.sqrt(), one, true);
        value += w * (deterministic() - base - uplift(zero));
    }
    (control, value)
}

fn hhw_prices<T: Real>(s: &HaentjensInthoutHhwAdiSpec<T>) -> (T, T) {
    let t = s.expiry;
    let cash = s.strike * (-s.initial_rate_r0 * t).exp();
    if t.val() == 0. {
        let v = intrinsic(s.spot, s.strike, true);
        return (v, v);
    }
    // Normalize by the discounted strike and express time in units of T.
    let input = [
        s.spot / cash,
        s.initial_var_v0 * t,
        s.mean_rev_kappa_v * t,
        s.long_var_theta_v * t,
        s.vol_of_vol_sigma_v * t,
        s.rate_mean_rev_kappa_r * t,
        s.rate_vol_sigma_r * t * t.sqrt(),
        s.corr_spot_vol,
        s.corr_spot_rate,
    ];
    if !input.iter().all(T::all_lanes_finite)
        || input[..7].iter().any(|v| v.val() < 0.)
        || cash.val() <= 0.
        || s.spot.val() <= 0.
        || !ql_math::is_psd_correlation3(input[7].val(), input[8].val(), 0.)
    {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan);
    }
    let (base, price) = if input.iter().any(|v| v.shares_recorded_node(v)) {
        // Keep the entire mesh off the caller's tape.
        use ql_ad::{Dual2, ScaledJetCoeff as Wide};
        let (b, p) = hhw_forward_calls(std::array::from_fn(|i| {
            if input[i].has_nonzero_derivative_lanes() {
                Dual2::<9>::variable(input[i].val(), i)
            } else {
                Dual2::from_value(input[i].val())
            }
        }));
        let lift = |jet: Dual2<9>| {
            T::lift_jet2_fn(
                &input,
                jet.val,
                |i| Wide::from_f64(jet.d1[i]),
                |i, j| Wide::from_f64(jet.d2[i][j]),
            )
        };
        (lift(b), lift(p))
    } else {
        hhw_forward_calls(input)
    };
    (base * cash, price * cash)
}

/// European HHW call with a flat initial curve at r0 and zero variance–rate
/// correlation. A Fourier control prices the independent-rate model. The
/// Hundsdorfer–Verwer solve adds the change due to spot–rate correlation.
pub fn evaluate_haentjens_inthout_heston_hull_white_adi<T: Real>(
    s: &HaentjensInthoutHhwAdiSpec<T>,
) -> HaentjensInthoutHhwAdiReport<T> {
    let t = s.expiry;
    let kv = s.mean_rev_kappa_v;
    let kr = s.rate_mean_rev_kappa_r;
    // Normalize time to obtain the average without dividing by the expiry.
    let (_, _, vbar) = ql_models::HestonQeMoments::new(kv * t, T::one())
        .evaluate(s.initial_var_v0, s.long_var_theta_v);
    let vp = s.rate_vol_sigma_r * s.rate_vol_sigma_r * t * t * t * integrated_decay_square(kr * t);
    let sqrt_vbar = vbar.sqrt();
    let cross =
        s.corr_spot_rate * sqrt_vbar * s.rate_vol_sigma_r * t * t * decay_moment2(kr * t) * 2.0;
    let theta_hv = T::from_f64(hundsdorfer_verwer_theta());
    let heston_skew_adj =
        s.corr_spot_vol * s.vol_of_vol_sigma_v * vbar * t * t * decay_ratio(kv * t) * 0.25;
    let total = (vbar * t + vp + heston_skew_adj + cross).max_val(T::zero());
    let (decoupled_call, hhw_call) = hhw_prices(s);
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
    /// Cash coefficients on 1, S/K, (S/K)² using the full in-the-money sample.
    pub regression_betas: [T; 3],
    pub european_put_mc_price: T,
    pub european_put_bs_exact: T,
    pub lsm_primal_lower_bound: T,
    pub lsm_control_variate_price: T,
    pub rogers_dual_upper_bound: T,
    pub early_exercise_premium: T,
    /// Dual estimate minus the control-variate primal estimate.
    pub primal_dual_duality_gap: T,
}

// Longstaff–Schwartz regression on in-the-money states. The three
// regressors and response are dimensionless. Keep the ridge because a
// leave-one-out sample can have fewer than three in-the-money paths.
fn lsm_fit<T: Real>(paths: &[(T, T); 6], omit: Option<usize>) -> [T; 3] {
    let mut gram = [[T::zero(); 3]; 3];
    let mut rhs = [T::zero(); 3];
    for (i, row) in gram.iter_mut().enumerate() {
        row[i] = T::from_f64(1e-6);
    }
    for (i, &(s, y)) in paths.iter().enumerate() {
        if omit == Some(i) || s.val() >= 1. {
            continue;
        }
        let x = [T::one(), s, s * s];
        for j in 0..3 {
            rhs[j] += x[j] * y;
            for k in 0..3 {
                gram[j][k] += x[j] * x[k];
            }
        }
    }
    checked_small_solve(gram, rhs).unwrap_or([T::from_f64(f64::NAN); 3])
}

/// Bermudan put exercisable at 0, T/2 and T. Each valuation path is held
/// out of the fit and the time-zero decision. Bounds are Monte Carlo
/// estimates in expectation for independent standard-normal paths.
///
/// The control and dual use the same discounted European put martingale.
/// At the middle date its stopped payoff differs from the discounted
/// intrinsic by the exercise gain. At maturity the residual is zero.
/// The raw six-path cashflow estimate can differ by sampling noise.
pub fn evaluate_glasserman_lsm_and_rogers_dual_bound<T: Real>(
    spec: &GlassermanLsmDualUpperBoundSpec<T>,
) -> GlassermanLsmDualUpperBoundReport<T> {
    let (spot, k, r, vol, t) = (
        spec.spot_price,
        spec.strike_price,
        spec.risk_free_rate,
        spec.volatility,
        spec.maturity_years,
    );
    let zero = T::zero();
    let dt = t * 0.5;
    let df = (-r * dt).exp();
    let sd = if t.val() == 0. { zero } else { vol * dt.sqrt() };
    let drift = r * dt - sd * sd * 0.5;
    let euro = |s: T, tenor: T| black_scholes_price(s, k, vol, tenor, r, zero, false);
    let base = euro(spot, t);
    let g0 = intrinsic(spot, k, false);
    let gain0 = g0 - base;

    let mut fit = [(T::one(), zero); 6];
    let mut immediate = [zero; 6];
    let mut terminal = [zero; 6];
    let mut gain = [zero; 6];
    let mut sum_euro = zero;
    for i in 0..6 {
        let s1 = spot * (drift + sd * spec.shock_paths_t1[i]).exp();
        let s2 = s1 * (drift + sd * spec.shock_paths_t2[i]).exp();
        let g1 = intrinsic(s1, k, false);
        let y = df * intrinsic(s2, k, false);
        immediate[i] = df * g1;
        terminal[i] = df * y;
        sum_euro += terminal[i];
        if g1.val() > 0. {
            fit[i] = (s1 / k, y / k);
            // Continuing to expiry is always feasible. It dominates
            // early put exercise at nonpositive rates.
            if r.val() > 0. {
                gain[i] = df * (g1 - euro(s1, dt)).max_val(zero);
            }
        }
    }
    let states = fit.map(|(x, y)| (x.val(), y.val()));
    let mut sum_raw = zero;
    let mut sum_premium = zero;
    let mut sum_dual = zero;
    for i in 0..6 {
        // For each path estimate the gain from waiting at t=0 on the
        // other five states, using the exact last-period continuation.
        let other: f64 = gain
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, x)| x.val())
            .sum();
        let (cash, premium) = if gain0.val() > other / 5. {
            (g0, gain0)
        } else if gain[i].val() > 0. {
            let [a, b, c] = lsm_fit(&states, Some(i));
            let x = states[i].0;
            if 1. - x > a + x * (b + x * c) {
                (immediate[i], gain[i])
            } else {
                (terminal[i], zero)
            }
        } else {
            (terminal[i], zero)
        };
        sum_raw += cash;
        sum_premium += premium;
        sum_dual += gain0.max_val(gain[i]);
    }
    let premium = sum_premium / 6.;
    GlassermanLsmDualUpperBoundReport {
        regression_betas: lsm_fit(&fit, None).map(|x| x * k),
        european_put_mc_price: sum_euro / 6.,
        european_put_bs_exact: base,
        lsm_primal_lower_bound: sum_raw / 6.,
        lsm_control_variate_price: base + premium,
        rogers_dual_upper_bound: base + sum_dual / 6.,
        early_exercise_premium: premium,
        primal_dual_duality_gap: (sum_dual - sum_premium) / 6.,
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
    // Include the minimum axis sizes applied by the infallible wrappers.
    fn valid_work(&self) -> bool {
        self.nx
            .max(3)
            .checked_mul(self.nv.max(3))
            .and_then(|n| n.checked_mul(self.nt.max(2)))
            .is_some_and(|n| n <= 100_000_000)
    }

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
            || !self.valid_work()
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
        self.try_price_vanilla(p, market, is_call, false)
    }

    /// Checked American price; market is `(spot, strike, rate, dividend yield, expiry)`.
    pub fn try_price_american<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
    ) -> Result<T, crate::PdeError> {
        self.try_price_vanilla(p, market, is_call, true)
    }

    fn try_price_vanilla<T: Real>(
        &self,
        p: &HestonParams<T>,
        market: (T, T, T, T, T),
        is_call: bool,
        american: bool,
    ) -> Result<T, crate::PdeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_checked_inputs(p, market)?;
            self.run(
                p,
                market,
                AdiClaim::vanilla(is_call, american),
                T::from_f64(self.theta),
            )
            .map(|v| v.price)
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
        self.validate_checked_inputs(p, market)?;
        if !penalty_delta.is_finite() || penalty_delta <= 0. {
            return Err(crate::PdeError::InvalidGrid);
        }
        let claim = AdiClaim {
            penalty: Some(penalty_delta),
            ..AdiClaim::vanilla(is_call, true)
        };
        self.run(p, market, claim, T::from_f64(self.theta))
    }
}

#[derive(Clone, Copy)]
struct AdiClaim {
    lower: Option<f64>,
    upper: Option<f64>,
    hit: f64,
    terminal_rebate: Option<f64>,
    is_call: bool,
    american: bool,
    penalty: Option<f64>,
}

impl AdiClaim {
    fn vanilla(is_call: bool, american: bool) -> Self {
        Self {
            lower: None,
            upper: None,
            hit: 0.,
            terminal_rebate: None,
            is_call,
            american,
            penalty: None,
        }
    }
}

impl<T: Real> AmericanHestonLcpReport<T> {
    fn plain(price: T) -> Result<Self, crate::PdeError> {
        if !price.all_lanes_finite() {
            return Err(crate::PdeError::SolverFailed(
                "non-finite Heston ADI result",
            ));
        }
        Ok(Self {
            price,
            min_lambda: 0.,
            max_lambda: 0.,
            max_obstacle_violation: 0.,
            max_complementarity_residual: 0.,
            max_splitting_defect: 0.,
        })
    }

    fn with_price<U: Real>(self, price: U) -> AmericanHestonLcpReport<U> {
        AmericanHestonLcpReport {
            price,
            min_lambda: self.min_lambda,
            max_lambda: self.max_lambda,
            max_obstacle_violation: self.max_obstacle_violation,
            max_complementarity_residual: self.max_complementarity_residual,
            max_splitting_defect: self.max_splitting_defect,
        }
    }
}

struct LcpState<T> {
    lambda: Vec<T>,
    predictor: Vec<T>,
    tolerance: f64,
    defect: f64,
}
impl<T: Real> LcpState<T> {
    fn new(n: usize, tolerance: f64) -> Self {
        Self {
            lambda: vec![T::zero(); n],
            predictor: vec![T::zero(); n],
            tolerance,
            defect: 0.,
        }
    }
    fn advance(
        &mut self,
        scratch: &mut AdiScratch<T>,
        g: &AdiGrid<T>,
        step: (T, T, AdiScheme),
        edges: (T, T),
        exercise: &[T],
        u: &mut [T],
    ) -> Result<(), crate::PdeError> {
        const MAX_LCP_PASSES: usize = 8;
        let h = step.0;
        let nv = g.v.len();
        let last = u.len() - nv;
        u[..nv].fill(edges.0);
        u[last..].fill(edges.1);
        for _ in 0..MAX_LCP_PASSES {
            Fd2dHestonEngine::adi_step(
                scratch,
                g,
                step,
                edges,
                Some(&self.lambda),
                &mut self.predictor,
            );
            // Ikonen–Toivanen projection: U - U_tilde = h (lambda - lambda_prev).
            self.defect = 0.;
            for (i, &phi) in exercise.iter().enumerate().take(exercise.len() - 1).skip(1) {
                for j in 0..nv {
                    let k = i * nv + j;
                    let old = self.lambda[k];
                    let ut = self.predictor[k];
                    if !ut.all_lanes_finite() {
                        return Err(crate::PdeError::SolverFailed(
                            "non-finite American Heston predictor",
                        ));
                    }
                    let cand = old + (phi - ut) / h;
                    if cand.val() > 0. {
                        self.lambda[k] = cand;
                        u[k] = phi;
                    } else {
                        self.lambda[k] = T::zero();
                        u[k] = (ut - h * old).max_val(phi);
                    }
                    self.defect = self.defect.max((u[k].val() - ut.val()).abs());
                }
            }
            if self.defect <= self.tolerance {
                break;
            }
        }
        Ok(())
    }

    fn diagnostics(
        &self,
        result: &mut AmericanHestonLcpReport<T>,
        u: &[T],
        exercise: &[T],
        nv: usize,
    ) -> Result<(), crate::PdeError> {
        result.max_splitting_defect = self.defect;
        for (i, (&value, &lambda)) in u.iter().zip(&self.lambda).enumerate() {
            if !value.all_lanes_finite() || !lambda.all_lanes_finite() {
                return Err(crate::PdeError::SolverFailed(
                    "non-finite American Heston LCP state",
                ));
            }
            let gap = value.val() - exercise[i / nv].val();
            let l = lambda.val();
            result.min_lambda = result.min_lambda.min(l);
            result.max_lambda = result.max_lambda.max(l);
            result.max_obstacle_violation = result.max_obstacle_violation.max(-gap);
            result.max_complementarity_residual =
                result.max_complementarity_residual.max((l * gap).abs());
        }
        Ok(())
    }
}
