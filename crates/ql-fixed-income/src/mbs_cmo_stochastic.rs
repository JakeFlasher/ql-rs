//! Davidson--Levin (2014) multi-path QMC 1F Hull--White stochastic-rate Agency MBS
//! and per-period PAC / Support / Sequential / Z-Accrual / IO / PO CMO waterfall engine
//! with IFT tranche OAS solver and Option-Adjusted Key-Rate Durations (KRD) in `<T: Real>`.

use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::ou_moments::decay_ratio;
use ql_math::solve_monotone_spread_brent;
use ql_mc::{BridgeOrdering, BridgeUnits, BrownianSequence, SobolBrownianGenerator, SobolFamily};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum StochasticMbsCmoError {
    InvalidInput(&'static str),
    SimulationFailed,
    SolverFailed,
}

impl fmt::Display for StochasticMbsCmoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for StochasticMbsCmoError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StochasticCmoTrancheKind {
    Sequential,
    Pac { lower_psa: u32, upper_psa: u32 },
    Support,
    ZAccrual,
    InterestOnly,
    PrincipalOnly,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticCmoTrancheSpec<T: Real = f64> {
    pub name: String,
    pub kind: StochasticCmoTrancheKind,
    /// Initial face balance (`0` for pure `InterestOnly`; strictly positive for principal-bearing classes).
    pub initial_balance: T,
    /// Annual coupon paid on current tranche balance (`0` for `PrincipalOnly`;
    /// weight/strip rate for `InterestOnly`, which absorbs excess pool interest).
    pub coupon_rate: T,
    /// Lower priority value is paid earlier within its waterfall tier.
    pub priority: usize,
}

/// Module-scoped alias matching the stochastic CMO tranche specification.
pub type CmoTrancheSpec<T = f64> = StochasticCmoTrancheSpec<T>;

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticMbsCmoSpec<T: Real = f64> {
    pub initial_principal: T,
    /// Gross weighted-average mortgage coupon (WAC) driving borrower amortization & refi incentive.
    pub wac: T,
    /// Net pass-through coupon paid to MBS/CMO investors (`0 <= pass_through_coupon <= wac`).
    pub pass_through_coupon: T,
    pub maturity_months: usize,
    /// Weighted-average loan age in months (PSA seasoning offset).
    pub wala_months: usize,
    /// Strictly increasing curve pillar maturities (years) for zero-rate curve and KRD buckets.
    pub curve_pillar_times: Vec<f64>,
    /// Continuously compounded zero rates at each curve pillar.
    pub curve_zero_rates: Vec<T>,
    /// Hull--White 1F mean reversion speed `a >= 0`.
    pub hw_mean_reversion: T,
    /// Hull--White 1F short-rate volatility `sigma_r >= 0`.
    pub hw_short_rate_vol: T,
    /// Primary-secondary mortgage spread added to the pathwise affine 10Y par swap rate.
    pub mortgage_spread: T,
    /// Baseline turnover CPR plateau (e.g. `0.06` for 100% PSA).
    pub base_cpr: T,
    /// Maximum additional refinancing CPR (`base_cpr + max_refi_cpr < 1`).
    pub max_refi_cpr: T,
    /// Logistic S-curve steepness on refinancing incentive `WAC - R_refi`.
    pub refi_steepness: T,
    /// Refinancing threshold (closing cost hurdle) in rate units (e.g. `0.005` = 50 bps).
    pub refi_threshold: T,
    /// Exponential burnout decay rate on cumulative positive refi incentive exposure.
    pub burnout_rate: T,
    /// Asymptotic burnout floor in `(0, 1]`.
    pub burnout_floor: T,
    /// Continuous option-adjusted spread applied along each stochastic short-rate path.
    pub pool_oas: T,
    /// Total QMC paths (generated as Sobol Brownian-bridge antithetic pairs).
    pub num_paths: usize,
    /// Symmetric pillar bump size in basis points for KRD / effective OAD / OAC (e.g. `10.0`).
    pub krd_bump_bps: f64,
    /// CMO tranche waterfall definitions (leave empty for untranched pass-through pool).
    pub tranches: Vec<StochasticCmoTrancheSpec<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticCmoTrancheReport<T: Real = f64> {
    pub name: String,
    pub kind: StochasticCmoTrancheKind,
    pub price: T,
    pub oas: T,
    pub wal_years: T,
    pub effective_duration: T,
    pub effective_convexity: T,
    pub key_rate_durations: Vec<T>,
    pub expected_cashflows: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticCmoReport<T: Real = f64> {
    pub pool_price: T,
    pub pool_oas: T,
    pub pool_wal_years: T,
    pub pool_effective_duration: T,
    pub pool_effective_convexity: T,
    pub pool_key_rate_durations: Vec<T>,
    pub pool_expected_cashflows: Vec<T>,
    pub tranches: Vec<StochasticCmoTrancheReport<T>>,
    pub max_pathwise_cashflow_conservation_error: T,
    pub pv_conservation_error: T,
}

// ---------------------------------------------------------------------------
// Zero-curve interpolation, exact HW1F affine 10Y refi rate, and PAC schedules
// ---------------------------------------------------------------------------

fn interp_zero_rate<T: Real>(pillars: &[f64], rates: &[T], t: f64) -> T {
    if t <= pillars[0] || pillars.len() == 1 {
        return rates[0];
    }
    let last = pillars.len() - 1;
    if t >= pillars[last] {
        return rates[last];
    }
    let idx = pillars.partition_point(|&p| p < t);
    let t0 = pillars[idx - 1];
    let t1 = pillars[idx];
    let w = (t - t0) / (t1 - t0);
    rates[idx - 1] * (1.0 - w) + rates[idx] * w
}

#[inline]
fn curve_df<T: Real>(pillars: &[f64], rates: &[T], t: f64) -> T {
    if t <= 0.0 {
        return T::one();
    }
    (-interp_zero_rate(pillars, rates, t) * t).exp()
}

#[inline]
fn softplus_smooth<T: Real>(x: T, eps: f64) -> T {
    (x + (x * x + eps * eps).sqrt()) * 0.5
}

#[inline]
fn logistic_sigmoid<T: Real>(z: T) -> T {
    if z.val() > 35.0 {
        T::one()
    } else if z.val() < -35.0 {
        z.exp()
    } else {
        T::one() / (T::one() + (-z).exp())
    }
}

/// Level-payment scheduled principal for beginning balance `bal`, monthly gross rate `cm`,
/// and `n_rem >= 1` remaining monthly payments.
fn scheduled_principal<T: Real>(bal: T, cm: T, n_rem: usize) -> T {
    if n_rem <= 1 {
        return bal;
    }
    if cm.val().abs() < 1e-10 {
        return bal / (n_rem as f64);
    }
    let growth = (T::one() + cm).powf(n_rem as f64);
    bal * (cm / (growth - T::one()))
}

/// Deterministic monthly pool principal cashflows at a constant PSA speed (for PAC collar schedule).
fn deterministic_psa_principal_schedule<T: Real>(
    initial_principal: T,
    wac: T,
    maturity_months: usize,
    wala_months: usize,
    psa_speed: u32,
) -> Vec<T> {
    let cm = wac / 12.0;
    let psa_mult = (psa_speed as f64) / 100.0;
    let mut bal = initial_principal;
    let mut out = Vec::with_capacity(maturity_months);
    for m in 1..=maturity_months {
        let n_rem = maturity_months - m + 1;
        let prin = if n_rem == 1 {
            bal
        } else {
            let sp = scheduled_principal(bal, cm, n_rem);
            let age = (m + wala_months) as f64;
            let ramp = (age / 30.0).min(1.0);
            let cpr = (0.06 * psa_mult * ramp).min(0.999);
            let smm = 1.0 - (1.0 - cpr).powf(1.0 / 12.0);
            sp + (bal - sp) * smm
        };
        out.push(prin);
        bal -= prin;
    }
    out
}

/// Build monthly planned PAC principal schedules for every tranche index (empty for non-PAC tranches).
fn build_pac_schedules<T: Real>(spec: &StochasticMbsCmoSpec<T>) -> Vec<Vec<T>> {
    let mut schedules = vec![Vec::new(); spec.tranches.len()];
    for (idx, tr) in spec.tranches.iter().enumerate() {
        if let StochasticCmoTrancheKind::Pac {
            lower_psa,
            upper_psa,
        } = tr.kind
        {
            let p_lo = deterministic_psa_principal_schedule(
                spec.initial_principal,
                spec.wac,
                spec.maturity_months,
                spec.wala_months,
                lower_psa,
            );
            let p_hi = deterministic_psa_principal_schedule(
                spec.initial_principal,
                spec.wac,
                spec.maturity_months,
                spec.wala_months,
                upper_psa,
            );
            let mut raw = Vec::with_capacity(spec.maturity_months);
            let mut sum_raw = T::zero();
            for m in 0..spec.maturity_months {
                let v = p_lo[m].min_val(p_hi[m]);
                sum_raw += v;
                raw.push(v);
            }
            if sum_raw.val() > 1e-14 {
                let scale = tr.initial_balance / sum_raw;
                for v in &mut raw {
                    *v *= scale;
                }
            }
            schedules[idx] = raw;
        }
    }
    schedules
}

/// Generate `num_paths` rows of length `maturity_months` of standardized normal increments
/// using Sobol QMC Brownian-bridge paths paired with exact antithetic variates.
fn generate_sobol_antithetic_normals(
    num_paths: usize,
    maturity_months: usize,
) -> Result<Vec<Vec<f64>>, StochasticMbsCmoError> {
    let dt = 1.0 / 12.0;
    let times: Vec<f64> = (1..=maturity_months).map(|m| m as f64 * dt).collect();
    let mut sobol_gen = SobolBrownianGenerator::try_new(
        1,
        times,
        BridgeOrdering::Steps,
        BridgeUnits::Normalized,
        BrownianSequence::Sobol {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
        },
    )
    .map_err(|_| StochasticMbsCmoError::SimulationFailed)?;

    let mut paths = Vec::with_capacity(num_paths);
    while paths.len() < num_paths {
        let row = sobol_gen
            .next_path()
            .map_err(|_| StochasticMbsCmoError::SimulationFailed)?
            .to_vec();
        if paths.len() + 1 < num_paths {
            let anti: Vec<f64> = row.iter().map(|&z| -z).collect();
            paths.push(row);
            paths.push(anti);
        } else {
            paths.push(row);
        }
    }
    Ok(paths)
}

fn validate_spec<T: Real>(spec: &StochasticMbsCmoSpec<T>) -> Result<(), StochasticMbsCmoError> {
    use StochasticMbsCmoError::InvalidInput;
    let scalars = [
        spec.initial_principal,
        spec.wac,
        spec.pass_through_coupon,
        spec.hw_mean_reversion,
        spec.hw_short_rate_vol,
        spec.mortgage_spread,
        spec.base_cpr,
        spec.max_refi_cpr,
        spec.refi_steepness,
        spec.refi_threshold,
        spec.burnout_rate,
        spec.burnout_floor,
        spec.pool_oas,
    ];
    if scalars.iter().any(|x| !x.all_lanes_finite())
        || spec.initial_principal.val() <= 0.0
        || spec.wac.val() < 0.0
        || spec.pass_through_coupon.val() < 0.0
        || spec.pass_through_coupon.val() > spec.wac.val() + 1e-12
        || spec.maturity_months == 0
        || spec.maturity_months > 600
        || spec.curve_pillar_times.is_empty()
        || spec.curve_pillar_times.len() != spec.curve_zero_rates.len()
        || !spec
            .curve_pillar_times
            .iter()
            .all(|&t| t.is_finite() && t > 0.0)
        || !spec.curve_pillar_times.windows(2).all(|w| w[1] > w[0])
        || spec.curve_zero_rates.iter().any(|r| !r.all_lanes_finite())
        || spec.hw_mean_reversion.val() < 0.0
        || spec.hw_short_rate_vol.val() < 0.0
        || spec.base_cpr.val() < 0.0
        || spec.max_refi_cpr.val() < 0.0
        || spec.base_cpr.val() + spec.max_refi_cpr.val() >= 0.999
        || spec.refi_steepness.val() < 0.0
        || spec.burnout_rate.val() < 0.0
        || spec.burnout_floor.val() <= 0.0
        || spec.burnout_floor.val() > 1.0
        || spec.num_paths == 0
        || spec.num_paths > 65_536
        || !spec.krd_bump_bps.is_finite()
        || spec.krd_bump_bps <= 0.0
    {
        return Err(InvalidInput("invalid stochastic MBS/CMO specification"));
    }

    if !spec.tranches.is_empty() {
        let mut face_sum = 0.0;
        let mut has_io = false;
        let mut needs_io = false;
        for tr in &spec.tranches {
            if !tr.initial_balance.all_lanes_finite() || !tr.coupon_rate.all_lanes_finite() {
                return Err(InvalidInput("non-finite tranche parameter"));
            }
            match tr.kind {
                StochasticCmoTrancheKind::InterestOnly => {
                    if tr.initial_balance.val().abs() > 1e-12 || tr.coupon_rate.val() < 0.0 {
                        return Err(InvalidInput(
                            "InterestOnly tranche must have zero face and non-negative coupon weight",
                        ));
                    }
                    has_io = true;
                }
                StochasticCmoTrancheKind::PrincipalOnly => {
                    if tr.initial_balance.val() <= 0.0 || tr.coupon_rate.val().abs() > 1e-12 {
                        return Err(InvalidInput(
                            "PrincipalOnly tranche must have positive face and zero coupon",
                        ));
                    }
                    face_sum += tr.initial_balance.val();
                    if spec.pass_through_coupon.val() > 1e-12 {
                        needs_io = true;
                    }
                }
                StochasticCmoTrancheKind::Pac {
                    lower_psa,
                    upper_psa,
                } => {
                    if lower_psa == 0
                        || lower_psa > upper_psa
                        || tr.initial_balance.val() <= 0.0
                        || tr.coupon_rate.val() < 0.0
                        || tr.coupon_rate.val() > spec.pass_through_coupon.val() + 1e-12
                    {
                        return Err(InvalidInput(
                            "invalid PAC tranche collar, balance, or coupon",
                        ));
                    }
                    face_sum += tr.initial_balance.val();
                    if tr.coupon_rate.val() < spec.pass_through_coupon.val() - 1e-12 {
                        needs_io = true;
                    }
                }
                StochasticCmoTrancheKind::Sequential
                | StochasticCmoTrancheKind::Support
                | StochasticCmoTrancheKind::ZAccrual => {
                    if tr.initial_balance.val() <= 0.0
                        || tr.coupon_rate.val() < 0.0
                        || tr.coupon_rate.val() > spec.pass_through_coupon.val() + 1e-12
                    {
                        return Err(InvalidInput("invalid tranche balance or coupon"));
                    }
                    face_sum += tr.initial_balance.val();
                    if tr.coupon_rate.val() < spec.pass_through_coupon.val() - 1e-12 {
                        needs_io = true;
                    }
                }
            }
        }
        let tol = 1e-8 * spec.initial_principal.val().max(1.0);
        if (face_sum - spec.initial_principal.val()).abs() > tol {
            return Err(InvalidInput(
                "principal-bearing tranche balances must sum to pool initial_principal",
            ));
        }
        if needs_io && !has_io {
            return Err(InvalidInput(
                "excess coupon below pass_through_coupon requires an InterestOnly tranche",
            ));
        }
    }
    Ok(())
}

/// Output of one full QMC simulation pass on a given zero-rate curve (fixed normal paths).
struct SimulationPass<T: Real> {
    pool_pv: T,
    pool_wal: T,
    pool_expected_cf: Vec<T>,
    tranche_pvs: Vec<T>,
    tranche_wals: Vec<T>,
    tranche_expected_cf: Vec<Vec<T>>,
    max_pathwise_cf_err: T,
    /// Optional per-path, per-month `(tranche_cf, base_df)` stored only for OAS root-finding.
    target_tranche_flows: Vec<Vec<(T, T)>>,
}

/// Core multi-path HW1F + Davidson--Levin prepayment + monthly CMO waterfall simulation.
fn simulate_waterfall<T: Real>(
    spec: &StochasticMbsCmoSpec<T>,
    zero_rates: &[T],
    oas: T,
    normals: &[Vec<f64>],
    pac_schedules: &[Vec<T>],
    record_tranche_idx: Option<usize>,
) -> Result<SimulationPass<T>, StochasticMbsCmoError> {
    let m_tot = spec.maturity_months;
    let n_paths = normals.len();
    let n_tr = spec.tranches.len();
    let dt = 1.0 / 12.0;

    let a = spec.hw_mean_reversion;
    let sig = spec.hw_short_rate_vol;
    let phi = (-a * dt).exp();
    let sig_x = sig * (decay_ratio(a * (2.0 * dt)) * dt).sqrt();

    // Precompute exact discrete short-rate integral variance V_disc(m) and curve base DFs P(0, t_m)
    // plus HW1F affine 10Y zero-coupon bond coefficients for each month m = 1..=m_tot.
    let mut p0_m = Vec::with_capacity(m_tot);
    let mut v_disc_m = Vec::with_capacity(m_tot);
    let mut v_x_m = Vec::with_capacity(m_tot);
    let mut b_0_t_m = Vec::with_capacity(m_tot);
    let mut fwd_10y_ratio = Vec::with_capacity(m_tot);

    // Precompute B(a, k) for k = 1..=10 years for the 10Y affine swap rate.
    let mut b_tenors = [T::zero(); 10];
    for (idx, slot) in b_tenors.iter_mut().enumerate() {
        let tau = (idx + 1) as f64;
        *slot = decay_ratio(a * tau) * tau;
    }

    let mut v_xx = T::zero();
    let mut v_xs = T::zero();
    let mut v_ss = T::zero();
    let alpha_step = (T::one() + phi) * (0.5 * dt);
    let beta_step = sig_x * (0.5 * dt);

    for m in 1..=m_tot {
        let t_m = m as f64 * dt;
        let pm = curve_df(&spec.curve_pillar_times, zero_rates, t_m);
        p0_m.push(pm);

        let next_ss = v_ss
            + v_xs * alpha_step * 2.0
            + v_xx * (alpha_step * alpha_step)
            + beta_step * beta_step;
        let next_xs = phi * (v_xs + v_xx * alpha_step) + sig_x * beta_step;
        let next_xx = phi * phi * v_xx + sig_x * sig_x;
        v_ss = next_ss;
        v_xs = next_xs;
        v_xx = next_xx;
        v_disc_m.push(v_ss);

        let vx = sig * sig * (decay_ratio(a * (2.0 * t_m)) * t_m);
        let b0t = decay_ratio(a * t_m) * t_m;
        v_x_m.push(vx);
        b_0_t_m.push(b0t);

        let mut ratios = [T::zero(); 10];
        for (k_idx, slot) in ratios.iter_mut().enumerate() {
            let t_end = t_m + (k_idx + 1) as f64;
            let p_end = curve_df(&spec.curve_pillar_times, zero_rates, t_end);
            let b_tau = b_tenors[k_idx];
            // Exact HW1F affine convexity adjustment: -0.5 * (B(tau)^2 * V_x(t) + sigma^2 * B(t)^2 * B(tau)).
            let conv = (b_tau * b_tau * vx + sig * sig * b0t * b0t * b_tau) * (-0.5);
            *slot = (p_end / pm) * conv.exp();
        }
        fwd_10y_ratio.push(ratios);
    }

    // Priority-sorted tranche indices per waterfall tier.
    let mut pac_order: Vec<usize> = (0..n_tr)
        .filter(|&i| matches!(spec.tranches[i].kind, StochasticCmoTrancheKind::Pac { .. }))
        .collect();
    pac_order.sort_by_key(|&i| (spec.tranches[i].priority, i));

    let mut support_order: Vec<usize> = (0..n_tr)
        .filter(|&i| matches!(spec.tranches[i].kind, StochasticCmoTrancheKind::Support))
        .collect();
    support_order.sort_by_key(|&i| (spec.tranches[i].priority, i));

    let mut seq_po_order: Vec<usize> = (0..n_tr)
        .filter(|&i| {
            matches!(
                spec.tranches[i].kind,
                StochasticCmoTrancheKind::Sequential | StochasticCmoTrancheKind::PrincipalOnly
            )
        })
        .collect();
    seq_po_order.sort_by_key(|&i| (spec.tranches[i].priority, i));

    let mut z_order: Vec<usize> = (0..n_tr)
        .filter(|&i| matches!(spec.tranches[i].kind, StochasticCmoTrancheKind::ZAccrual))
        .collect();
    z_order.sort_by_key(|&i| (spec.tranches[i].priority, i));

    let io_indices: Vec<usize> = (0..n_tr)
        .filter(|&i| {
            matches!(
                spec.tranches[i].kind,
                StochasticCmoTrancheKind::InterestOnly
            )
        })
        .collect();
    let io_weight_sum: T = io_indices
        .iter()
        .fold(T::zero(), |acc, &i| acc + spec.tranches[i].coupon_rate);

    let cm_gross = spec.wac / 12.0;
    let cm_net = spec.pass_through_coupon / 12.0;
    let inv_paths = 1.0 / (n_paths as f64);

    let mut pool_pv = T::zero();
    let mut pool_wal_num = T::zero();
    let mut pool_expected_cf = vec![T::zero(); m_tot];

    let mut tranche_pvs = vec![T::zero(); n_tr];
    let mut tranche_wal_num = vec![T::zero(); n_tr];
    let mut tranche_wal_den = vec![T::zero(); n_tr];
    let mut tranche_expected_cf = vec![vec![T::zero(); m_tot]; n_tr];
    let mut max_pathwise_cf_err = T::zero();
    let mut target_tranche_flows = if record_tranche_idx.is_some() {
        vec![Vec::with_capacity(m_tot); n_paths]
    } else {
        Vec::new()
    };

    for (p_idx, z_row) in normals.iter().enumerate() {
        let mut x_prev = T::zero();
        let mut s_cum = T::zero();
        let mut pool_bal = spec.initial_principal;
        let mut burnout_integral = T::zero();

        let mut tr_bal: Vec<T> = spec.tranches.iter().map(|tr| tr.initial_balance).collect();
        let mut pac_cum_target = vec![T::zero(); n_tr];
        let mut pac_cum_paid = vec![T::zero(); n_tr];

        for (m_idx, &z_draw) in z_row.iter().enumerate() {
            let m = m_idx + 1;
            let t_m = m as f64 * dt;
            let n_rem = m_tot - m + 1;

            // 1. Evolve HW1F short-rate factor and exact discrete pathwise discount factor.
            let x_curr = phi * x_prev + sig_x * z_draw;
            s_cum += (x_prev + x_curr) * (0.5 * dt);
            x_prev = x_curr;

            let base_df = p0_m[m_idx] * (-s_cum - v_disc_m[m_idx] * 0.5).exp();
            let oas_df = base_df * (-oas * t_m).exp();

            // 2. Exact affine 10Y par swap rate + mortgage spread on this path at month m.
            let ratios = &fwd_10y_ratio[m_idx];
            let mut ann_10y = T::zero();
            let mut p_10y = T::one();
            for k_idx in 0..10 {
                let p_k = ratios[k_idx] * (-b_tenors[k_idx] * x_curr).exp();
                ann_10y += p_k;
                if k_idx == 9 {
                    p_10y = p_k;
                }
            }
            let swap_10y = (T::one() - p_10y) / ann_10y;
            let refi_rate = swap_10y + spec.mortgage_spread;

            // 3. Davidson--Levin smooth S-curve refi incentive modulated by path-integral burnout.
            let incentive = spec.wac - refi_rate;
            let excess_inc = incentive - spec.refi_threshold;
            let s_curve = logistic_sigmoid(spec.refi_steepness * excess_inc);
            let burnout_mult = spec.burnout_floor
                + (T::one() - spec.burnout_floor) * (-spec.burnout_rate * burnout_integral).exp();
            burnout_integral += softplus_smooth(excess_inc, 1e-4) * dt;

            let seasoning = (((m + spec.wala_months) as f64) / 30.0).min(1.0);
            let cpr = (spec.base_cpr + spec.max_refi_cpr * burnout_mult * s_curve) * seasoning;
            let smm = T::one() - (T::one() - cpr).powf(1.0 / 12.0);

            // 4. Pool interest, scheduled principal, prepayment, and total pool cashflow.
            let pool_int = pool_bal * cm_net;
            let total_prin = if n_rem == 1 {
                pool_bal
            } else {
                let sched_p = scheduled_principal(pool_bal, cm_gross, n_rem);
                let prepay = (pool_bal - sched_p) * smm;
                sched_p + prepay
            };
            let pool_cf = pool_int + total_prin;
            pool_bal -= total_prin;

            pool_pv += pool_cf * oas_df * inv_paths;
            pool_wal_num += total_prin * (t_m * inv_paths);
            pool_expected_cf[m_idx] += pool_cf * inv_paths;

            // 5. Per-period CMO waterfall (interest + Z-accrual redirection + principal priority tiers).
            if n_tr > 0 {
                let mut tr_int = vec![T::zero(); n_tr];
                let mut tr_prin = vec![T::zero(); n_tr];
                let mut non_io_int_sum = T::zero();
                let mut non_z_bal_sum = T::zero();

                for (i, tr) in spec.tranches.iter().enumerate() {
                    if tr.kind != StochasticCmoTrancheKind::InterestOnly {
                        let c_i = tr_bal[i] * (tr.coupon_rate / 12.0);
                        tr_int[i] = c_i;
                        non_io_int_sum += c_i;
                        if tr.kind != StochasticCmoTrancheKind::ZAccrual {
                            non_z_bal_sum += tr_bal[i];
                        }
                    }
                }

                // Allocate exact excess pool interest to IO strip tranche(s).
                if !io_indices.is_empty() {
                    let excess_int = pool_int - non_io_int_sum;
                    if io_weight_sum.val() > 1e-14 {
                        for &i in &io_indices {
                            tr_int[i] = excess_int * (spec.tranches[i].coupon_rate / io_weight_sum);
                        }
                    } else {
                        let eq = T::from_f64(1.0 / io_indices.len() as f64);
                        for &i in &io_indices {
                            tr_int[i] = excess_int * eq;
                        }
                    }
                }

                // Z-Accrual interest redirection into principal pool while non-Z balances remain.
                let mut avail_prin = total_prin;
                let mut non_z_need = (non_z_bal_sum - total_prin).max_val(T::zero());
                for &i in &z_order {
                    let redirect = tr_int[i].min_val(non_z_need);
                    tr_int[i] -= redirect;
                    tr_bal[i] += redirect;
                    avail_prin += redirect;
                    non_z_need -= redirect;
                }

                // Tier 1: PAC scheduled principal (including cumulative catch-up).
                for &i in &pac_order {
                    pac_cum_target[i] += pac_schedules[i][m_idx];
                    let shortfall = (pac_cum_target[i] - pac_cum_paid[i]).max_val(T::zero());
                    let due = tr_bal[i].min_val(shortfall);
                    let paid = avail_prin.min_val(due);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    pac_cum_paid[i] += paid;
                    avail_prin -= paid;
                }

                // Tier 2: Support tranches absorb prepayments above PAC schedule.
                for &i in &support_order {
                    let paid = avail_prin.min_val(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    avail_prin -= paid;
                }

                // Tier 3: Sequential and PrincipalOnly tranches.
                for &i in &seq_po_order {
                    let paid = avail_prin.min_val(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    avail_prin -= paid;
                }

                // Tier 4: Residual PAC bust-through after Support is exhausted.
                for &i in &pac_order {
                    let paid = avail_prin.min_val(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    pac_cum_paid[i] += paid;
                    avail_prin -= paid;
                }

                // Tier 5: Z-Accrual tranches once all earlier tranches have retired.
                for &i in &z_order {
                    let paid = avail_prin.min_val(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    avail_prin -= paid;
                }

                let mut cf_sum = T::zero();
                for i in 0..n_tr {
                    let cf_i = tr_int[i] + tr_prin[i];
                    cf_sum += cf_i;
                    tranche_pvs[i] += cf_i * oas_df * inv_paths;
                    tranche_expected_cf[i][m_idx] += cf_i * inv_paths;
                    if spec.tranches[i].kind == StochasticCmoTrancheKind::InterestOnly {
                        tranche_wal_num[i] += cf_i * (t_m * inv_paths);
                        tranche_wal_den[i] += cf_i * inv_paths;
                    } else {
                        tranche_wal_num[i] += tr_prin[i] * (t_m * inv_paths);
                        tranche_wal_den[i] += tr_prin[i] * inv_paths;
                    }
                    if record_tranche_idx == Some(i) {
                        target_tranche_flows[p_idx].push((cf_i, base_df));
                    }
                }
                let err = (cf_sum - pool_cf).abs();
                max_pathwise_cf_err = max_pathwise_cf_err.max_val(err);
            }
        }
    }

    let pool_wal = pool_wal_num / spec.initial_principal;
    let mut tranche_wals = Vec::with_capacity(n_tr);
    for i in 0..n_tr {
        let wal = if tranche_wal_den[i].val() > 1e-14 {
            tranche_wal_num[i] / tranche_wal_den[i]
        } else {
            T::zero()
        };
        tranche_wals.push(wal);
    }

    if !pool_pv.all_lanes_finite()
        || !pool_wal.all_lanes_finite()
        || tranche_pvs.iter().any(|v| !v.all_lanes_finite())
        || tranche_wals.iter().any(|v| !v.all_lanes_finite())
    {
        return Err(StochasticMbsCmoError::SimulationFailed);
    }

    Ok(SimulationPass {
        pool_pv,
        pool_wal,
        pool_expected_cf,
        tranche_pvs,
        tranche_wals,
        tranche_expected_cf,
        max_pathwise_cf_err,
        target_tranche_flows,
    })
}

/// Price a stochastic-rate Agency MBS & CMO waterfall under 1F Hull--White QMC paths,
/// returning pool and tranche PVs, WALs, exact conservation diagnostics, effective OAD/OAC,
/// and curve-pillar Key-Rate OAS Durations (KRD).
pub fn try_price_stochastic_cmo_waterfall<T: Real>(
    spec: &StochasticMbsCmoSpec<T>,
) -> Result<StochasticCmoReport<T>, StochasticMbsCmoError> {
    TapeScope::rollback_on_err(|| {
        validate_spec(spec)?;
        let normals = generate_sobol_antithetic_normals(spec.num_paths, spec.maturity_months)?;
        let pac_schedules = build_pac_schedules(spec);

        let base = simulate_waterfall(
            spec,
            &spec.curve_zero_rates,
            spec.pool_oas,
            &normals,
            &pac_schedules,
            None,
        )?;

        let n_tr = spec.tranches.len();
        let n_pil = spec.curve_zero_rates.len();
        let h = spec.krd_bump_bps * 1e-4;

        // Parallel shift for Option-Adjusted Effective Duration (OAD) and Effective Convexity (OAC).
        let up_par: Vec<T> = spec.curve_zero_rates.iter().map(|&r| r + h).collect();
        let dn_par: Vec<T> = spec.curve_zero_rates.iter().map(|&r| r - h).collect();
        let pass_up =
            simulate_waterfall(spec, &up_par, spec.pool_oas, &normals, &pac_schedules, None)?;
        let pass_dn =
            simulate_waterfall(spec, &dn_par, spec.pool_oas, &normals, &pac_schedules, None)?;

        let eff_dur = |v0: T, vu: T, vd: T| -> T {
            if v0.val().abs() <= 1e-18 {
                T::zero()
            } else {
                (vd - vu) / (v0 * (2.0 * h))
            }
        };
        let eff_conv = |v0: T, vu: T, vd: T| -> T {
            if v0.val().abs() <= 1e-18 {
                T::zero()
            } else {
                ((vu - v0) + (vd - v0)) / (v0 * (h * h))
            }
        };

        let pool_effective_duration = eff_dur(base.pool_pv, pass_up.pool_pv, pass_dn.pool_pv);
        let pool_effective_convexity = eff_conv(base.pool_pv, pass_up.pool_pv, pass_dn.pool_pv);

        let mut pool_krds = Vec::with_capacity(n_pil);
        let mut tranche_krds = vec![Vec::with_capacity(n_pil); n_tr];

        for k in 0..n_pil {
            let mut z_up = spec.curve_zero_rates.clone();
            let mut z_dn = spec.curve_zero_rates.clone();
            z_up[k] = z_up[k] + h;
            z_dn[k] = z_dn[k] - h;
            let p_u =
                simulate_waterfall(spec, &z_up, spec.pool_oas, &normals, &pac_schedules, None)?;
            let p_d =
                simulate_waterfall(spec, &z_dn, spec.pool_oas, &normals, &pac_schedules, None)?;
            pool_krds.push(eff_dur(base.pool_pv, p_u.pool_pv, p_d.pool_pv));
            for i in 0..n_tr {
                tranche_krds[i].push(eff_dur(
                    base.tranche_pvs[i],
                    p_u.tranche_pvs[i],
                    p_d.tranche_pvs[i],
                ));
            }
        }

        let pv_conservation_error = if n_tr == 0 {
            T::zero()
        } else {
            let sum_tr = base
                .tranche_pvs
                .iter()
                .copied()
                .fold(T::zero(), |a, b| a + b);
            (sum_tr - base.pool_pv).abs()
        };

        let mut tranches = Vec::with_capacity(n_tr);
        for (i, tr) in spec.tranches.iter().enumerate() {
            let dur = eff_dur(
                base.tranche_pvs[i],
                pass_up.tranche_pvs[i],
                pass_dn.tranche_pvs[i],
            );
            let conv = eff_conv(
                base.tranche_pvs[i],
                pass_up.tranche_pvs[i],
                pass_dn.tranche_pvs[i],
            );
            if !dur.all_lanes_finite()
                || !conv.all_lanes_finite()
                || tranche_krds[i].iter().any(|x| !x.all_lanes_finite())
            {
                return Err(StochasticMbsCmoError::SimulationFailed);
            }
            tranches.push(StochasticCmoTrancheReport {
                name: tr.name.clone(),
                kind: tr.kind,
                price: base.tranche_pvs[i],
                oas: spec.pool_oas,
                wal_years: base.tranche_wals[i],
                effective_duration: dur,
                effective_convexity: conv,
                key_rate_durations: tranche_krds[i].clone(),
                expected_cashflows: base.tranche_expected_cf[i].clone(),
            });
        }

        Ok(StochasticCmoReport {
            pool_price: base.pool_pv,
            pool_oas: spec.pool_oas,
            pool_wal_years: base.pool_wal,
            pool_effective_duration,
            pool_effective_convexity,
            pool_key_rate_durations: pool_krds,
            pool_expected_cashflows: base.pool_expected_cf,
            tranches,
            max_pathwise_cashflow_conservation_error: base.max_pathwise_cf_err,
            pv_conservation_error,
        })
    })
}

/// Solve the Option-Adjusted Spread (OAS) for a specific CMO tranche matching `target_price`,
/// lifting exact 1st- and 2nd-order AD sensitivities (`Dual`/`Dual2`/`TapeVar`) via IFT and
/// computing Option-Adjusted Effective Duration, Convexity, and Curve-Pillar KRDs at the solved OAS.
pub fn solve_stochastic_cmo_tranche_oas<T: Real>(
    spec: &StochasticMbsCmoSpec<T>,
    tranche_index: usize,
    target_price: T,
) -> Result<StochasticCmoTrancheReport<T>, StochasticMbsCmoError> {
    use StochasticMbsCmoError::{InvalidInput, SolverFailed};
    TapeScope::rollback_on_err(|| {
        validate_spec(spec)?;
        if tranche_index >= spec.tranches.len() {
            return Err(InvalidInput("tranche_index out of bounds"));
        }
        if !target_price.all_lanes_finite() || target_price.val() <= 0.0 {
            return Err(InvalidInput("target_price must be finite and positive"));
        }

        let normals = generate_sobol_antithetic_normals(spec.num_paths, spec.maturity_months)?;
        let pac_schedules = build_pac_schedules(spec);

        // Simulate once to obtain pathwise tranche cashflows & risk-free discount factors.
        let base = simulate_waterfall(
            spec,
            &spec.curve_zero_rates,
            T::zero(),
            &normals,
            &pac_schedules,
            Some(tranche_index),
        )?;

        let dt = 1.0 / 12.0;
        let inv_paths = 1.0 / (normals.len() as f64);
        let flows = &base.target_tranche_flows;
        let scale = target_price.val();

        // Strictly decreasing monotone PV(s) in continuous OAS s.
        let pv_at_f64 = |s: f64| -> f64 {
            let mut sum = 0.0;
            for path in flows {
                for (m_idx, &(cf, df0)) in path.iter().enumerate() {
                    let t_m = (m_idx + 1) as f64 * dt;
                    sum += cf.val() * df0.val() * (-s * t_m).exp();
                }
            }
            sum * inv_paths
        };
        let residual = |s: f64| -> Option<f64> {
            let pv = pv_at_f64(s);
            (pv.is_finite() && pv > 0.0).then_some((pv - scale) / pv.max(scale))
        };

        let s_star = if residual(spec.pool_oas.val()) == Some(0.0) {
            spec.pool_oas.val()
        } else {
            let at_zero = residual(0.0).ok_or(SolverFailed)?;
            solve_monotone_spread_brent(at_zero, at_zero.signum(), 200, SolverFailed, |s| {
                Ok(residual(s))
            })?
        };

        // Exact 1st- and 2nd-order IFT lift of the solved OAS wrt target_price and all spec inputs.
        let mut pv_t = T::zero();
        let mut slope_t = T::zero();
        let mut curv_f64 = 0.0;
        for path in flows {
            for (m_idx, &(cf, df0)) in path.iter().enumerate() {
                let t_m = (m_idx + 1) as f64 * dt;
                let term = cf * df0 * ((-s_star * t_m).exp() * inv_paths);
                pv_t += term;
                slope_t -= (term / scale) * t_m;
                curv_f64 += (term.val() / scale) * t_m * t_m;
            }
        }
        let oas = try_ift_lift_1d(s_star, |_| (pv_t - target_price) / scale, slope_t, curv_f64)
            .map_err(|_| SolverFailed)?;

        // Re-evaluate tranche PV at lifted OAS to confirm repricing and exact AD parity.
        let mut repriced = T::zero();
        for path in flows {
            for (m_idx, &(cf, df0)) in path.iter().enumerate() {
                let t_m = (m_idx + 1) as f64 * dt;
                repriced += cf * df0 * (-oas * t_m).exp() * inv_paths;
            }
        }
        if !repriced.all_lanes_finite()
            || (repriced.val() - target_price.val()).abs() / target_price.val() > 1e-10
        {
            return Err(SolverFailed);
        }

        // Compute Option-Adjusted Effective Duration, Effective Convexity, and Pillar KRDs
        // holding the solved tranche OAS fixed across curve bumps.
        let n_pil = spec.curve_zero_rates.len();
        let h = spec.krd_bump_bps * 1e-4;
        let up_par: Vec<T> = spec.curve_zero_rates.iter().map(|&r| r + h).collect();
        let dn_par: Vec<T> = spec.curve_zero_rates.iter().map(|&r| r - h).collect();
        let pass_up = simulate_waterfall(spec, &up_par, oas, &normals, &pac_schedules, None)?;
        let pass_dn = simulate_waterfall(spec, &dn_par, oas, &normals, &pac_schedules, None)?;

        let v0 = repriced;
        let vu = pass_up.tranche_pvs[tranche_index];
        let vd = pass_dn.tranche_pvs[tranche_index];
        let effective_duration = (vd - vu) / (v0 * (2.0 * h));
        let effective_convexity = ((vu - v0) + (vd - v0)) / (v0 * (h * h));

        let mut key_rate_durations = Vec::with_capacity(n_pil);
        for k in 0..n_pil {
            let mut z_up = spec.curve_zero_rates.clone();
            let mut z_dn = spec.curve_zero_rates.clone();
            z_up[k] = z_up[k] + h;
            z_dn[k] = z_dn[k] - h;
            let p_u = simulate_waterfall(spec, &z_up, oas, &normals, &pac_schedules, None)?;
            let p_d = simulate_waterfall(spec, &z_dn, oas, &normals, &pac_schedules, None)?;
            key_rate_durations.push(
                (p_d.tranche_pvs[tranche_index] - p_u.tranche_pvs[tranche_index])
                    / (v0 * (2.0 * h)),
            );
        }

        let tr = &spec.tranches[tranche_index];
        if !oas.all_lanes_finite()
            || !effective_duration.all_lanes_finite()
            || !effective_convexity.all_lanes_finite()
            || key_rate_durations.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(SolverFailed);
        }

        Ok(StochasticCmoTrancheReport {
            name: tr.name.clone(),
            kind: tr.kind,
            price: repriced,
            oas,
            wal_years: base.tranche_wals[tranche_index],
            effective_duration,
            effective_convexity,
            key_rate_durations,
            expected_cashflows: base.tranche_expected_cf[tranche_index].clone(),
        })
    })
}
