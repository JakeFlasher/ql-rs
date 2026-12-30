use crate::{Dual2, Real, smooth_positive_part, try_ift_lift_1d};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeneishWahlenHkas32ForensicBifurcationSpec<T: Real = f64> {
    pub dsri: T,
    pub gmi: T,
    pub aqi: T,
    pub sgi: T,
    pub depi: T,
    pub sgai: T,
    pub lvgi: T,
    pub tata: T,
    pub net_income: T,
    pub operating_cash_flow: T,
    pub average_total_assets: T,
    pub convertible_issue_proceeds: T,
    pub convertible_face_value: T,
    pub contractual_coupon_rate: T,
    pub comparable_straight_debt_yield: T,
    pub direct_issuance_transaction_costs: T,
    pub maturity_years: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeneishWahlenHkas32ForensicBifurcationReport<T: Real = f64> {
    pub beneish_8var_m_score: T,
    pub manipulation_probit_probability: T,
    pub sloan_balance_sheet_accrual_ratio: T,
    pub hkas32_gross_liability_component: T,
    pub hkas32_gross_equity_reserve_component: T,
    pub hkas32_net_liability_carrying_amount: T,
    pub hkas32_net_equity_carrying_amount: T,
    pub hkas32_proceeds_conservation_error: T,
    pub year1_effective_interest_expense: T,
}

// Present value factors for final principal and one coupon each year.
// Compose discounted blocks without dividing by the yield at par.
fn debt_factors<T: Real>(df: T, mut years: usize) -> (T, T) {
    let (mut principal, mut annuity) = (T::one(), T::zero());
    let (mut block, mut payments) = (df, df);
    while years != 0 {
        if years & 1 != 0 {
            annuity += principal * payments;
            principal *= block;
        }
        years >>= 1;
        if years != 0 {
            payments += block * payments;
            block *= block;
        }
    }
    (principal, annuity)
}

// HKFRS 9 effective interest discounts the contractual payments to the
// liability after its share of issuance costs (HKAS 32, paragraph 38).
fn first_interest<T: Real>(face: T, coupon: T, net: T, years: usize, market_df: f64) -> T {
    if years == 1 {
        return (face - net) + face * coupon;
    }
    let target = net / face;
    if !(target.val() > 0. && target.all_lanes_finite()) {
        return T::from_f64(f64::NAN);
    }
    let (mut lo, mut hi) = (0.0_f64, market_df);
    if coupon.val() > 0. {
        hi = hi.min(target.val() / coupon.val());
    }
    for _ in 0..64 {
        let d = lo.midpoint(hi);
        if d == lo || d == hi {
            break;
        }
        let (p, a) = debt_factors(d, years);
        if p + a * coupon.val() < target.val() {
            lo = d;
        } else {
            hi = d;
        }
    }
    let d = lo.midpoint(hi);
    let (p, a) = debt_factors(Dual2::<1>::variable(d, 0), years);
    let df = try_ift_lift_1d(
        d,
        |_| coupon * a.val + p.val - target,
        coupon * a.d1[0] + p.d1[0],
        coupon.val() * a.d2[0][0] + p.d2[0][0],
    );
    match df {
        Ok(df) if df.val() > 0. => net * ((T::one() - df) / df),
        _ => T::from_f64(f64::NAN),
    }
}

/// Annual coupons and redemption at par. The comparable yield values the
/// gross liability. Net effective interest includes the allocated issue costs.
pub fn evaluate_beneish_wahlen_forensic_mscore_and_hkas32_bifurcation<T: Real>(
    s: &BeneishWahlenHkas32ForensicBifurcationSpec<T>,
) -> BeneishWahlenHkas32ForensicBifurcationReport<T> {
    let m = T::from_f64(-4.84)
        + T::from_f64(0.92) * s.dsri
        + T::from_f64(0.528) * s.gmi
        + T::from_f64(0.404) * s.aqi
        + T::from_f64(0.892) * s.sgi
        + T::from_f64(0.115) * s.depi
        - T::from_f64(0.172) * s.sgai
        + T::from_f64(4.679) * s.tata
        - T::from_f64(0.327) * s.lvgi;
    let prob = m.norm_cdf();
    let assets = s.average_total_assets.abs();
    let accrual = (s.net_income - s.operating_cash_flow)
        / if assets.val() == 0. {
            T::from_f64(1e-12)
        } else {
            assets
        };
    let n = s.maturity_years.max(1);
    let df = T::one() / (T::one() + s.comparable_straight_debt_yield).max_val(T::from_f64(1e-6));
    let (principal, annuity) = debt_factors(df, n);
    let liability = s.convertible_face_value * (principal + s.contractual_coupon_rate * annuity);
    let equity = s.convertible_issue_proceeds - liability;
    let proceeds = s.convertible_issue_proceeds;
    let share = if proceeds.val() > 0. {
        (proceeds - s.direct_issuance_transaction_costs) / proceeds
    } else {
        T::one() - s.direct_issuance_transaction_costs / proceeds.abs().max_val(T::from_f64(1e-12))
    };
    let net_liability = liability * share;
    let net_equity = equity * share;
    let conservation = net_liability + net_equity
        - (s.convertible_issue_proceeds - s.direct_issuance_transaction_costs);
    BeneishWahlenHkas32ForensicBifurcationReport {
        beneish_8var_m_score: m,
        manipulation_probit_probability: prob,
        sloan_balance_sheet_accrual_ratio: accrual,
        hkas32_gross_liability_component: liability,
        hkas32_gross_equity_reserve_component: equity,
        hkas32_net_liability_carrying_amount: net_liability,
        hkas32_net_equity_carrying_amount: net_equity,
        hkas32_proceeds_conservation_error: conservation,
        year1_effective_interest_expense: first_interest(
            s.convertible_face_value,
            s.contractual_coupon_rate,
            net_liability,
            n,
            df.val(),
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GriewankRevolveBsbAdjointSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub sigma_min: T,
    pub sigma_max: T,
    pub bsb_switching_steepness: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GriewankRevolveBsbAdjointReport<T: Real = f64> {
    pub primal_bsb_option_value: T,
    pub full_tape_adjoint_sigma_max_vega: T,
    pub revolve_checkpointed_sigma_max_vega: T,
    pub revolve_checkpointed_rate_rho: T,
    pub full_tape_vs_revolve_adjoint_error: T,
    pub memory_compression_ratio: T,
}

struct BsbStepCtx<T> {
    spot: [T; 5],
    strike: T,
    dt: T,
    discount: T,
    r: T,
    sig_min: T,
    sig_max: T,
    steep: T,
}

#[derive(Clone, Copy)]
struct BsbRow<T> {
    left: T,
    right: T,
    d_vol: T,
    d_spread: T,
    d_left_rate: T,
    d_right_rate: T,
}

// Fixed Dirichlet rows at the two ends. Reverse solves use the same
// elimination after interchanging the lower and upper diagonals.
fn solve_bsb<T: Real>(rows: &[BsbRow<T>; 3], mut rhs: [T; 5], transpose: bool) -> [T; 5] {
    let mut lower = [T::zero(); 4];
    let mut upper = lower;
    let mut diag = [T::one(); 5];
    for (i, row) in rows.iter().enumerate() {
        lower[i] = -row.left;
        upper[i + 1] = -row.right;
        diag[i + 1] += row.left + row.right;
    }
    if transpose {
        std::mem::swap(&mut lower, &mut upper);
    }
    for i in 1..5 {
        let factor = lower[i - 1] / diag[i - 1];
        diag[i] -= factor * upper[i - 1];
        rhs[i] -= factor * rhs[i - 1];
    }
    rhs[4] /= diag[4];
    for i in (0..4).rev() {
        rhs[i] = (rhs[i] - upper[i] * rhs[i + 1]) / diag[i];
    }
    rhs
}

impl<T: Real> BsbStepCtx<T> {
    fn rows(&self, u: [T; 5]) -> [BsbRow<T>; 3] {
        core::array::from_fn(|j| {
            let i = j + 1;
            let ratio = self.spot[i] / 5.;
            let gamma = (u[i - 1] - u[i] * 2. + u[i + 1]) / 25.;
            let z = self.steep * gamma;
            let exp = (-z.abs()).exp();
            let inv = T::one() / (T::one() + exp);
            let weight = if z.val() < 0. { exp * inv } else { inv };
            let gap = self.sig_max - self.sig_min;
            let sig = self.sig_min + gap * weight;
            let multiplier = self.dt * ratio * ratio * sig;
            let diffusion = multiplier * sig * 0.5;
            // Keep both transition coefficients nonnegative under all
            // admissible volatilities. Use one-sided drift only if needed.
            let w = if self.r.val().abs() <= self.sig_min.val().powi(2) * ratio.val() {
                0.5
            } else if self.r.val() > 0. {
                1.
            } else {
                0.
            };
            let d_left_rate = self.dt * ratio * (w - 1.);
            let d_right_rate = self.dt * ratio * w;
            BsbRow {
                left: diffusion + self.r * d_left_rate,
                right: diffusion + self.r * d_right_rate,
                d_vol: multiplier * weight,
                d_spread: multiplier * gap * self.steep * exp * inv * inv / 25.,
                d_left_rate,
                d_right_rate,
            }
        })
    }

    fn boundary(&self, i: usize, step: usize) -> (T, T) {
        let tau = self.dt * (step as f64);
        let strike = self.strike * (-self.r * tau).exp();
        let (value, delta) = smooth_positive_part(self.spot[i] - strike, 2.);
        (value, delta * strike * tau)
    }

    fn step(&self, u: [T; 5], step: usize) -> [T; 5] {
        let mut rhs = u.map(|x| x * self.discount);
        for i in [0, 4] {
            rhs[i] = self.boundary(i, step + 1).0;
        }
        solve_bsb(&self.rows(u), rhs, false)
    }

    fn reverse(&self, mut next: [T; 5], mut state: impl FnMut(usize) -> [T; 5]) -> (T, T) {
        let mut adj = [T::zero(); 5];
        adj[2] = T::one();
        let mut vega = T::zero();
        let mut rho = T::zero();
        for step in (0..6).rev() {
            let u = state(step);
            let rows = self.rows(u);
            let lambda = solve_bsb(&rows, adj, true);
            adj = [T::zero(); 5];
            for i in [0, 4] {
                rho += lambda[i] * self.boundary(i, step + 1).1;
            }
            // Differentiate A(u) next = rhs(u) at fixed next, then
            // contract rhs' − A' next with the transpose solution.
            for (j, row) in rows.iter().enumerate() {
                let i = j + 1;
                let left = next[i - 1] - next[i];
                let right = next[i + 1] - next[i];
                let spread = lambda[i] * (left + right);
                let switching = spread * row.d_spread;
                adj[i - 1] += switching;
                adj[i] += lambda[i] * self.discount - switching * 2.;
                adj[i + 1] += switching;
                vega += spread * row.d_vol;
                rho += lambda[i]
                    * (row.d_left_rate * left + row.d_right_rate * right
                        - self.dt * self.discount * u[i]);
            }
            next = u;
        }
        (vega, rho)
    }
}

/// Five spatial nodes, six steps and a smooth volatility switch. Diffusion
/// and drift are implicit at the preceding state's volatility. The ratio
/// counts saved states in the two sweeps, excluding working storage.
pub fn evaluate_griewank_revolve_checkpointed_bsb_pde_adjoint<T: Real>(
    spec: &GriewankRevolveBsbAdjointSpec<T>,
) -> GriewankRevolveBsbAdjointReport<T> {
    let s0 = spec.spot_price.max_val(T::from_f64(10.));
    let strike = spec.strike_price.max_val(T::from_f64(10.));
    let dt = spec.maturity_years.max_val(T::from_f64(1e-4)) / 6.;
    let ctx = BsbStepCtx {
        spot: [s0 - 10., s0 - 5., s0, s0 + 5., s0 + 10.],
        strike,
        dt,
        discount: (-spec.risk_free_rate * dt).exp(),
        r: spec.risk_free_rate,
        sig_min: spec.sigma_min,
        sig_max: spec.sigma_max,
        steep: spec.bsb_switching_steepness,
    };
    let initial = ctx.spot.map(|s| smooth_positive_part(s - strike, 2.).0);
    let mut terminal = initial;
    let (vega_full, rho_full) = {
        let mut states = [initial; 6];
        for (i, state) in states.iter_mut().enumerate() {
            *state = terminal;
            terminal = ctx.step(terminal, i);
        }
        ctx.reverse(terminal, |i| states[i])
    };
    let middle = (0..3).fold(initial, |state, i| ctx.step(state, i));
    let (vega_rev, rho_rev) = ctx.reverse(terminal, |i| {
        let (first, state) = if i < 3 { (0, initial) } else { (3, middle) };
        (first..i).fold(state, |state, j| ctx.step(state, j))
    });
    let adj_err = (vega_full - vega_rev)
        .abs()
        .max_val((rho_full - rho_rev).abs());
    GriewankRevolveBsbAdjointReport {
        primal_bsb_option_value: terminal[2],
        full_tape_adjoint_sigma_max_vega: vega_full,
        revolve_checkpointed_sigma_max_vega: vega_rev,
        revolve_checkpointed_rate_rho: rho_rev,
        full_tape_vs_revolve_adjoint_error: adj_err,
        memory_compression_ratio: T::from_f64(6. / 2.),
    }
}
