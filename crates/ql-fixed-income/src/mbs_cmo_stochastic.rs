//! Agency MBS and CMO waterfalls with antithetic Sobol Hull–White paths.
//! The refinancing rule combines a logistic response, seasoning and
//! exponential burnout using the supplied coefficients. Discounting uses
//! the discrete trapezoidal rate integral with a Gaussian variance correction.

use crate::mbs_and_cpi::{
    cmo_face_matches, per_unit, psa_principal_schedule, scheduled_fraction, seasoning_ramp,
};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::decay_ratio;
use ql_math::solve_monotone_spread_brent;
use ql_mc::{BridgeOrdering, BridgeUnits, BrownianSequence, SobolBrownianGenerator, SobolFamily};
use std::fmt;

pub(crate) mod bump;
use bump::{Bump, Scenario};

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
    /// Both sides include changes to refinancing and waterfall allocation.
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
    /// Average receipt time weighted by positive principal, or by interest for IO.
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

// Left pillar and interpolation weight of its right neighbour.
// A zero weight also covers both constant-extrapolation regions.
fn zero_weights(pillars: &[f64], t: f64) -> (usize, f64) {
    if t <= pillars[0] {
        return (0, 0.);
    }
    let last = pillars.len() - 1;
    if t >= pillars[last] {
        return (last, 0.);
    }
    let i = pillars.partition_point(|&p| p < t) - 1;
    (i, (t - pillars[i]) / (pillars[i + 1] - pillars[i]))
}

fn interp_zero_rate<T: Real>(pillars: &[f64], rates: &[T], t: f64) -> T {
    let (i, w) = zero_weights(pillars, t);
    if w == 0. {
        rates[i]
    } else {
        rates[i] * (1. - w) + rates[i + 1] * w
    }
}

#[inline]
fn curve_df<T: Real>(pillars: &[f64], rates: &[T], t: f64) -> T {
    if t <= 0.0 {
        return T::one();
    }
    (-interp_zero_rate(pillars, rates, t) * t).exp()
}

// All curve scenarios use the same collateral schedule and waterfall priorities.
struct Waterfall<T> {
    scheduled: Vec<T>,
    coupons: Vec<(T, T)>,
    pac_schedules: Vec<Vec<T>>,
    pac_order: Vec<usize>,
    residual_order: Vec<usize>,
    z_order: Vec<usize>,
    io_alloc: Vec<(usize, T)>,
}
impl<T: Real> Waterfall<T> {
    fn new(spec: &StochasticMbsCmoSpec<T>) -> Self {
        use StochasticCmoTrancheKind::*;
        let scheduled: Vec<_> = (1..=spec.maturity_months)
            .rev()
            .map(scheduled_fraction(spec.wac))
            .collect();
        let projection = |psa: u32| {
            psa_principal_schedule(
                &scheduled,
                spec.initial_principal,
                T::from_f64(psa as f64 / 100.),
                spec.wala_months,
            )
        };
        let mut pac_schedules = vec![Vec::new(); spec.tranches.len()];
        let mut pac_order = Vec::new();
        let mut residual_order = Vec::new();
        let mut z_order = Vec::new();
        let mut io_indices = Vec::new();
        for (i, tr) in spec.tranches.iter().enumerate() {
            match tr.kind {
                Pac {
                    lower_psa,
                    upper_psa,
                } => {
                    let mut amounts = projection(lower_psa);
                    let mut sum = T::zero();
                    for (p, q) in amounts.iter_mut().zip(projection(upper_psa)) {
                        *p = p.min_val(q);
                        sum += *p;
                    }
                    if sum.val() > 0. {
                        let scale = tr.initial_balance / sum;
                        for p in &mut amounts {
                            *p *= scale;
                        }
                    }
                    pac_schedules[i] = amounts;
                    pac_order.push(i);
                }
                InterestOnly => io_indices.push(i),
                ZAccrual => z_order.push(i),
                _ => residual_order.push(i),
            }
        }
        // Support is paid before sequential and PO classes. Input order breaks ties.
        for order in [&mut pac_order, &mut residual_order, &mut z_order] {
            order.sort_by_key(|&i| {
                (
                    spec.tranches[i].kind != Support,
                    spec.tranches[i].priority,
                    i,
                )
            });
        }
        let io_scale = io_indices
            .iter()
            .map(|&i| spec.tranches[i].coupon_rate.val())
            .fold(0., f64::max);
        let io_alloc: Vec<_> = if io_scale == 0. {
            io_indices
                .iter()
                .map(|&i| (i, T::from_f64(1. / io_indices.len() as f64)))
                .collect()
        } else {
            let weight = |i: usize| spec.tranches[i].coupon_rate / io_scale;
            let sum = io_indices.iter().fold(T::zero(), |v, &i| v + weight(i));
            io_indices.iter().map(|&i| (i, weight(i) / sum)).collect()
        };

        let coupons = spec
            .tranches
            .iter()
            .map(|tr| {
                let excess = if io_alloc.is_empty() || tr.kind == InterestOnly {
                    T::zero()
                } else {
                    // A full pass-through coupon leaves no strip on that face.
                    (spec.pass_through_coupon - tr.coupon_rate) / 12.
                };
                (tr.coupon_rate / 12., excess)
            })
            .collect();
        Self {
            scheduled,
            coupons,
            pac_schedules,
            pac_order,
            residual_order,
            z_order,
            io_alloc,
        }
    }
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
    let h = spec.krd_bump_bps * 1e-4;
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
        || spec.pass_through_coupon.val() > spec.wac.val()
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
        || spec.base_cpr.val() + spec.max_refi_cpr.val() >= 1.
        || spec.refi_steepness.val() < 0.0
        || spec.burnout_rate.val() < 0.0
        || spec.burnout_floor.val() <= 0.0
        || spec.burnout_floor.val() > 1.0
        || spec.num_paths == 0
        || spec.num_paths > 65_536
        || h <= 0.
        || !(h * h).is_finite()
        || h * h == 0.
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
            use StochasticCmoTrancheKind::*;
            let bad = tr.initial_balance.val() <= 0.
                || tr.coupon_rate.val() < 0.
                || tr.coupon_rate.val() > spec.pass_through_coupon.val();
            match tr.kind {
                InterestOnly => {
                    if tr.initial_balance.val() != 0. || tr.coupon_rate.val() < 0. {
                        return Err(InvalidInput(
                            "InterestOnly tranche must have zero face and non-negative coupon weight",
                        ));
                    }
                    has_io = true;
                    continue;
                }
                PrincipalOnly if bad || tr.coupon_rate.val() != 0. => {
                    return Err(InvalidInput(
                        "PrincipalOnly tranche must have positive face and zero coupon",
                    ));
                }
                Pac {
                    lower_psa,
                    upper_psa,
                } if bad || lower_psa == 0 || lower_psa > upper_psa => {
                    return Err(InvalidInput(
                        "invalid PAC tranche collar, balance, or coupon",
                    ));
                }
                _ if bad => return Err(InvalidInput("invalid tranche balance or coupon")),
                _ => {}
            }
            face_sum += tr.initial_balance.val();
            needs_io |= tr.coupon_rate.val() < spec.pass_through_coupon.val();
        }
        if !cmo_face_matches(spec.initial_principal.val(), face_sum, spec.tranches.len()) {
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
struct SimulationPass<T: Real, S = T> {
    pool_pv: S,
    pool_wal: T,
    pool_expected_cf: Vec<T>,
    tranche_pvs: Vec<S>,
    tranche_wals: Vec<T>,
    tranche_expected_cf: Vec<Vec<T>>,
    max_pathwise_cf_err: T,
    /// Mean risk-free discount by month when cash is independent of rates.
    mean_df: Vec<T>,
    /// Target cash times its risk-free discount, in path then month order.
    target_tranche_flows: Vec<T>,
}

/// Run the monthly waterfall with common Hull–White shocks. Bumped
/// curves need only PVs, so skip cashflow histories and WAL on those runs.
fn simulate_waterfall<T: Real, S: Scenario<T>, const REPORT: bool>(
    spec: &StochasticMbsCmoSpec<T>,
    zero_rates: &[T],
    key: Option<usize>,
    oas: T,
    normals: &[Vec<f64>],
    plan: &Waterfall<T>,
    record_tranche_idx: Option<usize>,
) -> Result<SimulationPass<T, S>, StochasticMbsCmoError> {
    let flat = S::flat;
    let zero = flat(T::zero());

    let exposure = |t: f64| {
        if !S::CENTERED {
            return 0.;
        }
        let weight = if let Some(k) = key {
            let (i, w) = zero_weights(&spec.curve_pillar_times, t);
            if k == i {
                1. - w
            } else if k == i + 1 {
                w
            } else {
                0.
            }
        } else {
            1.
        };
        t * weight * spec.krd_bump_bps * 1e-4
    };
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
    let mut discounts = Vec::with_capacity(m_tot);
    let mut v_disc_m = Vec::with_capacity(m_tot);
    let active = |x: T| x.val() != 0. || x.has_nonzero_derivative_lanes();
    let refi = active(spec.max_refi_cpr) && m_tot > 1;
    let rate_dependent = refi
        && (active(spec.refi_steepness)
            || (m_tot > 2 && active(spec.burnout_rate) && active(T::one() - spec.burnout_floor)));
    let mut mean_df = if rate_dependent {
        Vec::new()
    } else {
        vec![T::zero(); m_tot]
    };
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
        discounts.push((S::shifted(pm, -exposure(t_m)), (-oas * t_m).exp()));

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

        if !rate_dependent || m == m_tot {
            continue;
        }
        let vx = sig * sig * (decay_ratio(a * (2.0 * t_m)) * t_m);
        let b0t = decay_ratio(a * t_m) * t_m;

        let mut ratios = [zero; 10];
        for (k_idx, slot) in ratios.iter_mut().enumerate() {
            let t_end = t_m + (k_idx + 1) as f64;
            let p_end = curve_df(&spec.curve_pillar_times, zero_rates, t_end);
            let b_tau = b_tenors[k_idx];
            // Exact HW1F affine convexity adjustment: -0.5 * (B(tau)^2 * V_x(t) + sigma^2 * B(t)^2 * B(tau)).
            let conv = (b_tau * b_tau * vx + sig * sig * b0t * b0t * b_tau) * (-0.5);
            *slot = S::shifted((p_end / pm) * conv.exp(), exposure(t_m) - exposure(t_end));
        }
        fwd_10y_ratio.push(ratios);
    }

    let Waterfall {
        scheduled,
        coupons,
        pac_schedules,
        pac_order,
        residual_order,
        z_order,
        io_alloc,
    } = plan;
    let cm_net = spec.pass_through_coupon / 12.0;
    let inv_paths = 1.0 / (n_paths as f64);

    let mut pool_pv = zero;
    let mut pool_wal_num = T::zero();
    let n_months = if REPORT { m_tot } else { 0 };
    let n_classes = if REPORT { n_tr } else { 0 };
    let mut pool_expected_cf = vec![T::zero(); n_months];

    let mut tranche_pvs = vec![zero; n_tr];
    let mut tranche_wal_num = vec![T::zero(); n_classes];
    let mut tranche_wal_den = vec![T::zero(); n_classes];
    let mut tranche_expected_cf = vec![vec![T::zero(); n_months]; n_classes];
    let mut max_pathwise_cf_err = T::zero();
    let mut target_tranche_flows = Vec::new();
    if record_tranche_idx.is_some() {
        target_tranche_flows
            .try_reserve_exact(n_paths * m_tot)
            .map_err(|_| StochasticMbsCmoError::SimulationFailed)?;
    }
    let mut tr_int = vec![zero; n_tr];
    let mut tr_prin = vec![zero; n_tr];
    let mut tr_bal = vec![zero; n_tr];
    let mut pac_cum_target = vec![T::zero(); n_tr];
    let mut pac_cum_paid = vec![zero; n_tr];

    for z_row in normals {
        let mut x_prev = T::zero();
        let mut s_cum = T::zero();
        let mut pool_bal = flat(spec.initial_principal);
        let mut burnout_integral = zero;

        for (b, tr) in tr_bal.iter_mut().zip(&spec.tranches) {
            *b = flat(tr.initial_balance);
        }
        pac_cum_target.fill(T::zero());
        pac_cum_paid.fill(zero);

        for (m_idx, &z_draw) in z_row.iter().enumerate() {
            let m = m_idx + 1;
            let t_m = m as f64 * dt;

            // HW factor and discount using the trapezoidal rate integral.
            let x_curr = phi * x_prev + sig_x * z_draw;
            s_cum += (x_prev + x_curr) * (0.5 * dt);
            x_prev = x_curr;

            let (discount, spread) = discounts[m_idx];
            let base_df = discount.scale((-s_cum - v_disc_m[m_idx] * 0.5).exp());
            let oas_df = base_df.scale(spread);
            if REPORT && !rate_dependent {
                mean_df[m_idx] += base_df.center() * inv_paths;
            }

            // Affine ten-year par swap rate plus mortgage spread.
            let refi_cpr = if let Some(ratios) = fwd_10y_ratio.get(m_idx) {
                let mut ann_10y = zero;
                let mut p_10y = flat(T::one());
                for k_idx in 0..10 {
                    let p_k = ratios[k_idx].scale((-b_tenors[k_idx] * x_curr).exp());
                    ann_10y += p_k;
                    if k_idx == 9 {
                        p_10y = p_k;
                    }
                }
                let swap_10y = (flat(T::one()) - p_10y).quotient(ann_10y);
                let refi_rate = swap_10y + flat(spec.mortgage_spread);
                let excess = flat(spec.wac) - refi_rate - flat(spec.refi_threshold);
                let response = excess.scale(spec.refi_steepness).logistic();
                let exponent = burnout_integral.scale(-spec.burnout_rate);
                let burn = flat(spec.burnout_floor)
                    + exponent.exponential().scale(T::one() - spec.burnout_floor);
                burnout_integral += excess.smooth_positive() * dt;
                burn.scale(spec.max_refi_cpr) * response
            } else if refi && m < m_tot {
                flat(spec.max_refi_cpr * 0.5)
            } else {
                zero
            };
            let cpr = (flat(spec.base_cpr) + refi_cpr) * seasoning_ramp(spec.wala_months, m);
            let pool_int = pool_bal.scale(cm_net);
            let total_prin = pool_bal.principal(scheduled[m_idx], cpr);
            let pool_cf = pool_int + total_prin;
            pool_bal -= total_prin;
            pool_pv += pool_cf * oas_df * inv_paths;
            if REPORT {
                pool_wal_num += total_prin.center() * (t_m * inv_paths);
                pool_expected_cf[m_idx] += pool_cf.center() * inv_paths;
            }

            // Interest, Z-accrual redirection and principal priority tiers.
            if n_tr > 0 {
                tr_prin.fill(zero);
                let mut excess_int = zero;
                let mut non_z_bal_sum = zero;

                for (i, tr) in spec.tranches.iter().enumerate() {
                    if tr.kind != StochasticCmoTrancheKind::InterestOnly {
                        let (coupon, excess) = coupons[i];
                        tr_int[i] = tr_bal[i].scale(coupon);
                        if !io_alloc.is_empty() {
                            excess_int += tr_bal[i].scale(excess);
                        }
                        if tr.kind != StochasticCmoTrancheKind::ZAccrual {
                            non_z_bal_sum += tr_bal[i];
                        }
                    }
                }

                // Allocate the coupon differential to IO strips.
                for &(i, weight) in io_alloc {
                    tr_int[i] = excess_int.scale(weight);
                }

                // Z-Accrual interest redirection into principal pool while non-Z balances remain.
                let mut avail_prin = total_prin;
                let mut non_z_need = (non_z_bal_sum - total_prin).positive();
                for &i in z_order {
                    let redirect = tr_int[i].minimum(non_z_need);
                    tr_int[i] -= redirect;
                    tr_bal[i] += redirect;
                    avail_prin += redirect;
                    non_z_need -= redirect;
                }

                // PAC scheduled principal (including cumulative catch-up).
                for &i in pac_order {
                    pac_cum_target[i] += pac_schedules[i][m_idx];
                    let shortfall = (flat(pac_cum_target[i]) - pac_cum_paid[i]).positive();
                    let due = tr_bal[i].minimum(shortfall);
                    let paid = avail_prin.minimum(due);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    pac_cum_paid[i] += paid;
                    avail_prin -= paid;
                }

                // Support, then sequential and PO classes.
                for &i in residual_order {
                    let paid = avail_prin.minimum(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    avail_prin -= paid;
                }

                // Residual PAC bust-through after Support is exhausted.
                for &i in pac_order {
                    let paid = avail_prin.minimum(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    pac_cum_paid[i] += paid;
                    avail_prin -= paid;
                }

                // Z-Accrual tranches once all earlier tranches have retired.
                for &i in z_order {
                    let paid = avail_prin.minimum(tr_bal[i]);
                    tr_bal[i] -= paid;
                    tr_prin[i] += paid;
                    avail_prin -= paid;
                }

                let mut cf_sum = T::zero();
                for i in 0..n_tr {
                    let cf_i = tr_int[i] + tr_prin[i];
                    tranche_pvs[i] += cf_i * oas_df * inv_paths;
                    if !REPORT {
                        continue;
                    }
                    cf_sum += cf_i.center();
                    tranche_expected_cf[i][m_idx] += cf_i.center() * inv_paths;
                    let weight = if spec.tranches[i].kind == StochasticCmoTrancheKind::InterestOnly
                    {
                        cf_i
                    } else {
                        tr_prin[i]
                    };
                    tranche_wal_num[i] += weight.center() * (t_m * inv_paths);
                    tranche_wal_den[i] += weight.center() * inv_paths;
                    if record_tranche_idx == Some(i) {
                        target_tranche_flows.push(cf_i.center() * base_df.center());
                    }
                }
                if REPORT {
                    let err = (cf_sum - pool_cf.center()).abs();
                    max_pathwise_cf_err = max_pathwise_cf_err.max_val(err);
                }
            }
        }
    }

    let pool_wal = pool_wal_num / spec.initial_principal;
    let mut tranche_wals = Vec::with_capacity(n_classes);
    for i in 0..n_classes {
        let wal = per_unit(tranche_wal_num[i], tranche_wal_den[i]);
        tranche_wals.push(wal);
    }

    if !max_pathwise_cf_err.all_lanes_finite()
        || pool_expected_cf
            .iter()
            .chain(tranche_expected_cf.iter().flatten())
            .any(|x| !x.all_lanes_finite())
        || !pool_pv.center().all_lanes_finite()
        || !pool_wal.all_lanes_finite()
        || tranche_pvs.iter().any(|v| !v.center().all_lanes_finite())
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
        mean_df,
    })
}

struct CurveRisk<T> {
    duration: T,
    convexity: T,
    krd: Vec<T>,
}

impl<T: Real> CurveRisk<T> {
    fn is_finite(&self) -> bool {
        self.duration.all_lanes_finite()
            && self.convexity.all_lanes_finite()
            && self.krd.iter().all(|v| v.all_lanes_finite())
    }
}

// One set of common-random-number bumps prices all requested claims at
// the same spread. None selects the pool and Some(i) selects tranche i.
fn curve_risks<T: Real>(
    spec: &StochasticMbsCmoSpec<T>,
    normals: &[Vec<f64>],
    plan: &Waterfall<T>,
    base: &SimulationPass<T>,
    oas: T,
    claims: &[(Option<usize>, T)],
) -> Result<Vec<CurveRisk<T>>, StochasticMbsCmoError> {
    let n_pil = spec.curve_zero_rates.len();
    let h = spec.krd_bump_bps * 1e-4;
    let mut risks: Vec<_> = claims
        .iter()
        .map(|_| CurveRisk {
            duration: T::zero(),
            convexity: T::zero(),
            krd: vec![T::zero(); n_pil],
        })
        .collect();
    if !base.mean_df.is_empty() {
        // For fixed flows, a pillar bump shifts only the interpolated
        // discount. Use exact finite differences on each monthly payment.
        for (m, &discount) in base.mean_df.iter().enumerate() {
            let t = (m + 1) as f64 * (1. / 12.);
            let df = discount * (-oas * t).exp();
            let (i, w) = zero_weights(&spec.curve_pillar_times, t);
            let (d, c) = crate::mbs_cmo_path_oas::discount_bump(t, h);
            let left = if w == 0. {
                d
            } else {
                ((1. - w) * t * h).sinh() / h
            };
            let right = (w * t * h).sinh() / h;
            for (&(class, price), risk) in claims.iter().zip(&mut risks) {
                let cash = match class {
                    None => base.pool_expected_cf[m],
                    Some(j) => base.tranche_expected_cf[j][m],
                };
                let weight = per_unit(cash * df, price);
                risk.duration += weight * d;
                risk.convexity += weight * c;
                risk.krd[i] += weight * left;
                if w != 0. {
                    risk.krd[i + 1] += weight * right;
                }
            }
        }
        return Ok(risks);
    }

    // Subtracting prices costs O(eps / h²) in convexity. At h <= eps^(1/4)
    // even a single subtraction can lose half of binary64 precision.
    let centered = h <= f64::EPSILON.sqrt().sqrt();
    let count = if n_pil == 1 { 0 } else { n_pil };
    for key in std::iter::once(None).chain((0..count).map(Some)) {
        let mut record = |j: usize, odd: T, even: T| {
            let p = claims[j].1;
            let risk = &mut risks[j];
            let duration = -per_unit(odd, p) / h;
            if let Some(i) = key {
                risk.krd[i] = duration;
            } else {
                risk.duration = duration;
                risk.convexity = per_unit(even, p) * 2. / (h * h);
                if n_pil == 1 {
                    risk.krd[0] = duration;
                }
            }
        };
        if centered {
            let pass = simulate_waterfall::<_, Bump<T>, false>(
                spec,
                &spec.curve_zero_rates,
                key,
                oas,
                normals,
                plan,
                None,
            )?;
            for (j, &(class, _)) in claims.iter().enumerate() {
                let x = class.map_or(pass.pool_pv, |i| pass.tranche_pvs[i]);
                record(j, x.odd, x.even);
            }
        } else {
            let shifted = |dr: f64| {
                let mut rates = spec.curve_zero_rates.clone();
                if let Some(i) = key {
                    rates[i] = rates[i] + dr;
                } else {
                    for r in &mut rates {
                        *r = *r + dr;
                    }
                }
                simulate_waterfall::<_, T, false>(spec, &rates, None, oas, normals, plan, None)
            };
            let u = shifted(h)?;
            let d = shifted(-h)?;
            for (j, &(class, p)) in claims.iter().enumerate() {
                let value =
                    |pass: &SimulationPass<T>| class.map_or(pass.pool_pv, |i| pass.tranche_pvs[i]);
                let (up, dn) = (value(&u), value(&d));
                record(j, (up - dn) * 0.5, ((up - p) + (dn - p)) * 0.5);
            }
        }
    }
    Ok(risks)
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
        let plan = Waterfall::new(spec);

        let base = simulate_waterfall::<_, T, true>(
            spec,
            &spec.curve_zero_rates,
            None,
            spec.pool_oas,
            &normals,
            &plan,
            None,
        )?;

        let n_tr = spec.tranches.len();
        let claims: Vec<_> = std::iter::once((None, base.pool_pv))
            .chain(
                base.tranche_pvs
                    .iter()
                    .enumerate()
                    .map(|(i, &pv)| (Some(i), pv)),
            )
            .collect();
        let risks = curve_risks(spec, &normals, &plan, &base, spec.pool_oas, &claims)?;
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

        if !pv_conservation_error.all_lanes_finite() || !risks.iter().all(CurveRisk::is_finite) {
            return Err(StochasticMbsCmoError::SimulationFailed);
        }
        let mut risks = risks.into_iter();
        let pool = risks
            .next()
            .ok_or(StochasticMbsCmoError::SimulationFailed)?;
        let mut tranches = Vec::with_capacity(n_tr);
        for (i, (risk, expected_cashflows)) in risks.zip(base.tranche_expected_cf).enumerate() {
            let tr = &spec.tranches[i];
            tranches.push(StochasticCmoTrancheReport {
                name: tr.name.clone(),
                kind: tr.kind,
                price: base.tranche_pvs[i],
                oas: spec.pool_oas,
                wal_years: base.tranche_wals[i],
                effective_duration: risk.duration,
                effective_convexity: risk.convexity,
                key_rate_durations: risk.krd,
                expected_cashflows,
            });
        }

        Ok(StochasticCmoReport {
            pool_price: base.pool_pv,
            pool_oas: spec.pool_oas,
            pool_wal_years: base.pool_wal,
            pool_effective_duration: pool.duration,
            pool_effective_convexity: pool.convexity,
            pool_key_rate_durations: pool.krd,
            pool_expected_cashflows: base.pool_expected_cf,
            tranches,
            max_pathwise_cashflow_conservation_error: base.max_pathwise_cf_err,
            pv_conservation_error,
        })
    })
}

/// Solve the Option-Adjusted Spread (OAS) for a specific CMO tranche matching `target_price`,
/// lifting AD sensitivities via implicit differentiation and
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
        let plan = Waterfall::new(spec);

        // Simulate once to obtain pathwise tranche cashflows & risk-free discount factors.
        let base = simulate_waterfall::<_, T, true>(
            spec,
            &spec.curve_zero_rates,
            None,
            T::zero(),
            &normals,
            &plan,
            Some(tranche_index),
        )?;

        let dt = 1.0 / 12.0;
        let inv_paths = 1.0 / (normals.len() as f64);
        let flows = || base.target_tranche_flows.chunks_exact(spec.maturity_months);
        let scale = target_price.val();

        // Strictly decreasing monotone PV(s) in continuous OAS s.
        let pv_at_f64 = |s: f64| -> f64 {
            let dfs: Vec<_> = (1..=spec.maturity_months)
                .map(|m| (-s * (m as f64 * dt)).exp())
                .collect();
            let sum = |weight: f64| {
                flows()
                    .flat_map(|path| path.iter().zip(&dfs))
                    .fold(0., |pv, (cf, &d)| pv + cf.val() * d * weight)
            };
            let pv = sum(1.) * inv_paths;
            if pv.is_finite() { pv } else { sum(inv_paths) }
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

        // Differentiate the spread on the same simulated tranche cashflows.
        let mut pv_t = T::zero();
        let mut slope_t = T::zero();
        let mut curv_f64 = 0.0;
        for path in flows() {
            for (m_idx, &cash) in path.iter().enumerate() {
                let t_m = (m_idx + 1) as f64 * dt;
                let term = cash * ((-s_star * t_m).exp() * inv_paths);
                pv_t += term;
                slope_t -= (term / scale) * t_m;
                curv_f64 += (term.val() / scale) * t_m * t_m;
            }
        }
        let price_at = |z: T| {
            let mut pv = T::zero();
            for path in flows() {
                for (m_idx, &cash) in path.iter().enumerate() {
                    let t_m = (m_idx + 1) as f64 * dt;
                    pv += cash * (-z * t_m).exp() * inv_paths;
                }
            }
            pv
        };
        let oas = ql_instruments::try_lift_cashflow_rate(
            s_star,
            || (pv_t - target_price) / scale,
            slope_t,
            curv_f64,
            |z| Ok((price_at(z) - target_price) / scale),
            |_| SolverFailed,
        )?;
        let repriced = price_at(oas);
        if !repriced.all_lanes_finite()
            || (repriced.val() - target_price.val()).abs() / target_price.val() > 1e-10
        {
            return Err(SolverFailed);
        }

        let risk = curve_risks(
            spec,
            &normals,
            &plan,
            &base,
            oas,
            &[(Some(tranche_index), repriced)],
        )?
        .pop()
        .ok_or(SolverFailed)?;
        if !oas.all_lanes_finite() || !risk.is_finite() {
            return Err(SolverFailed);
        }
        let tr = &spec.tranches[tranche_index];
        Ok(StochasticCmoTrancheReport {
            name: tr.name.clone(),
            kind: tr.kind,
            price: repriced,
            oas,
            wal_years: base.tranche_wals[tranche_index],
            effective_duration: risk.duration,
            effective_convexity: risk.convexity,
            key_rate_durations: risk.krd,
            expected_cashflows: base.tranche_expected_cf[tranche_index].clone(),
        })
    })
}
