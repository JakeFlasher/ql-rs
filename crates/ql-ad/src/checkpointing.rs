use crate::Real;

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
    let accrual = (s.net_income - s.operating_cash_flow)
        / s.average_total_assets.abs().max_val(T::from_f64(1e-12));
    let n = s.maturity_years.max(1);
    let mut liability = T::zero();
    let coupon = s.convertible_face_value * s.contractual_coupon_rate;
    let one_plus_y = (T::one() + s.comparable_straight_debt_yield).max_val(T::from_f64(1e-6));
    for i in 1..=n {
        let df = one_plus_y.powf(-(i as f64));
        liability += coupon * df;
        if i == n {
            liability += s.convertible_face_value * df;
        }
    }
    let equity = s.convertible_issue_proceeds - liability;
    let total_denom = (liability + equity).abs().max_val(T::from_f64(1e-12));
    let net_liability = liability - s.direct_issuance_transaction_costs * liability / total_denom;
    let net_equity = equity - s.direct_issuance_transaction_costs * equity / total_denom;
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
        year1_effective_interest_expense: net_liability * s.comparable_straight_debt_yield,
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
    s_grid: [T; 5],
    dx: T,
    dt: T,
    r: T,
    sig_min: T,
    sig_max: T,
    steep: T,
}

impl<T: Real> BsbStepCtx<T> {
    fn step(&self, u: [T; 5]) -> [T; 5] {
        let mut next = u;
        let inv_2dx = T::one() / (T::from_f64(2.0) * self.dx);
        let inv_dx2 = T::one() / (self.dx * self.dx);
        for i in 1..4 {
            let du = (u[i + 1] - u[i - 1]) * inv_2dx;
            let gamma = (u[i + 1] - T::from_f64(2.0) * u[i] + u[i - 1]) * inv_dx2;
            let sw = T::one() / (T::one() + (-self.steep * gamma).exp());
            let sig_eff = self.sig_min + (self.sig_max - self.sig_min) * sw;
            let pde_rhs = -self.r * u[i]
                + self.r * self.s_grid[i] * du
                + T::from_f64(0.5) * sig_eff * sig_eff * self.s_grid[i] * self.s_grid[i] * gamma;
            next[i] = u[i] + self.dt * pde_rhs;
        }
        next
    }

    fn step_vjp(&self, u: [T; 5], adj_next: [T; 5]) -> ([T; 5], T, T) {
        let mut adj_u = [T::zero(); 5];
        adj_u[0] = adj_next[0];
        adj_u[4] = adj_next[4];
        let inv_2dx = T::one() / (T::from_f64(2.0) * self.dx);
        let inv_dx2 = T::one() / (self.dx * self.dx);
        let mut d_sig_max = T::zero();
        let mut d_r = T::zero();

        for i in 1..4 {
            let lam = adj_next[i];
            let du = (u[i + 1] - u[i - 1]) * inv_2dx;
            let gamma = (u[i + 1] - T::from_f64(2.0) * u[i] + u[i - 1]) * inv_dx2;
            let sw = T::one() / (T::one() + (-self.steep * gamma).exp());
            let dsw_dg = self.steep * sw * (T::one() - sw);
            let sig_eff = self.sig_min + (self.sig_max - self.sig_min) * sw;
            let s2 = self.s_grid[i] * self.s_grid[i];

            let d_rhs_dgamma = T::from_f64(0.5)
                * s2
                * (sig_eff * sig_eff
                    + T::from_f64(2.0) * sig_eff * (self.sig_max - self.sig_min) * dsw_dg * gamma);
            let d_rhs_ddu = self.r * self.s_grid[i];

            adj_u[i] += lam
                * (T::one()
                    - self.dt * self.r
                    - self.dt * T::from_f64(2.0) * inv_dx2 * d_rhs_dgamma);
            adj_u[i + 1] += lam * self.dt * (inv_2dx * d_rhs_ddu + inv_dx2 * d_rhs_dgamma);
            adj_u[i - 1] += lam * self.dt * (-inv_2dx * d_rhs_ddu + inv_dx2 * d_rhs_dgamma);

            d_sig_max += lam * self.dt * (sig_eff * sw * s2 * gamma);
            d_r += lam * self.dt * (-u[i] + self.s_grid[i] * du);
        }
        (adj_u, d_sig_max, d_r)
    }
}

pub fn evaluate_griewank_revolve_checkpointed_bsb_pde_adjoint<T: Real>(
    spec: &GriewankRevolveBsbAdjointSpec<T>,
) -> GriewankRevolveBsbAdjointReport<T> {
    let s0 = spec.spot_price.max_val(T::from_f64(10.0));
    let k = spec.strike_price.max_val(T::from_f64(10.0));
    let dx = T::from_f64(5.0);
    let s_grid = [
        s0 - T::from_f64(2.0) * dx,
        s0 - dx,
        s0,
        s0 + dx,
        s0 + T::from_f64(2.0) * dx,
    ];
    let u0 = core::array::from_fn(|i| {
        let diff = s_grid[i] - k;
        T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(4.0)).sqrt())
    });
    let ctx = BsbStepCtx {
        s_grid,
        dx,
        dt: spec.maturity_years.max_val(T::from_f64(1e-4)) / T::from_f64(6.0),
        r: spec.risk_free_rate,
        sig_min: spec.sigma_min,
        sig_max: spec.sigma_max,
        steep: spec.bsb_switching_steepness,
    };

    // 1. Full-tape forward and reverse pass (stores all 6 states u^{(0)}..u^{(5)})
    let mut full_tape = [[T::zero(); 5]; 6];
    let mut u_cur = u0;
    for state in &mut full_tape {
        *state = u_cur;
        u_cur = ctx.step(u_cur);
    }
    let primal_val = u_cur[2];

    let mut adj_full = [T::zero(); 5];
    adj_full[2] = T::one();
    let mut vega_full = T::zero();
    for step in (0..6).rev() {
        let (adj_prev, dv, _) = ctx.step_vjp(full_tape[step], adj_full);
        adj_full = adj_prev;
        vega_full += dv;
    }

    // 2. Griewank-Walther Revolve binomial checkpointing with only c = 2 checkpoints (step 0 and step 3)
    let ckpt0 = u0;
    let mut ckpt3 = u0;
    for _ in 0..3 {
        ckpt3 = ctx.step(ckpt3);
    }
    let mut adj_rev = [T::zero(); 5];
    adj_rev[2] = T::one();
    let mut vega_rev = T::zero();
    let mut rho_rev = T::zero();

    for step in (0..6).rev() {
        let mut u_recomp = if step >= 3 { ckpt3 } else { ckpt0 };
        let base_step = if step >= 3 { 3 } else { 0 };
        for _ in base_step..step {
            u_recomp = ctx.step(u_recomp);
        }
        let (adj_prev, dv, dr) = ctx.step_vjp(u_recomp, adj_rev);
        adj_rev = adj_prev;
        vega_rev += dv;
        rho_rev += dr;
    }

    let dv_diff = vega_full - vega_rev;
    let adj_err = (dv_diff * dv_diff + T::from_f64(1e-30)).sqrt();

    GriewankRevolveBsbAdjointReport {
        primal_bsb_option_value: primal_val,
        full_tape_adjoint_sigma_max_vega: vega_full,
        revolve_checkpointed_sigma_max_vega: vega_rev,
        revolve_checkpointed_rate_rho: rho_rev,
        full_tape_vs_revolve_adjoint_error: adj_err,
        memory_compression_ratio: T::from_f64(6.0 / 2.0),
    }
}
