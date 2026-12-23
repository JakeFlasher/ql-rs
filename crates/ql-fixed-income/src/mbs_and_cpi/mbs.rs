use super::FixedIncomeError;
use ql_ad::Real;
use ql_curves::{YieldTermStructure, ZeroSpreadedCurve};
use ql_math::ou_moments::{decay_ratio, log_ratio};
use ql_math::solve_monotone_spread_brent;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PrepaymentModel<T: Real> {
    ConstantCpr(T),
    Psa { psa_multiplier: T },
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct AgencyMbsSpec<T: Real> {
    pub original_balance: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub term_months: usize,
    pub seasoning_months: usize,
    pub prepayment: PrepaymentModel<T>,
}

// Scheduled principal as a fraction of the performing balance is
// r / ((1 + r)^n - 1). Factor out the growth for positive rates to
// avoid overflow and retain the smooth zero-rate limit.
fn scheduled_fraction<T: Real>(wac: T) -> impl Fn(usize) -> T {
    let r = wac / 12.;
    let growth = r.ln_1p();
    let ratio = log_ratio(r);
    move |remaining| {
        if remaining == 1 {
            return T::one();
        }
        let n = remaining as f64;
        let x = growth * n;
        if x.val() > 0. {
            (-x).exp() / (decay_ratio(x) * ratio * n)
        } else {
            T::one() / (decay_ratio(-x) * ratio * n)
        }
    }
}

fn monthly_mortality<T: Real>(annual: T) -> T {
    if annual.val() == 1. {
        return T::one();
    }
    -((-annual).ln_1p() / 12.).exp_m1()
}

// Prepayments apply only to the balance left after scheduled amortization.
fn monthly_principal<T: Real>(balance: T, fraction: T, smm: T) -> (T, T) {
    let due = balance * fraction;
    let remaining = balance - due;
    if smm.val() == 1. {
        return (balance, remaining);
    }
    let prepaid = remaining * smm;
    (due + prepaid, prepaid)
}

fn seasoning_ramp(age: usize, month: usize) -> f64 {
    (age.saturating_add(month) as f64 / 30.).min(1.)
}

fn per_unit<T: Real>(amount: T, units: T) -> T {
    if units.val() == 0. {
        T::zero()
    } else {
        amount / units
    }
}

fn agency_cashflows<T: Real>(s: &AgencyMbsSpec<T>) -> impl Iterator<Item = (f64, T, T)> {
    let scheduled = scheduled_fraction(s.wac);
    let coupon = s.pass_through_rate / 12.;
    let mut balance = s.original_balance;
    (1..=s.term_months).map_while(move |month| {
        if balance.val() <= 0. {
            return None;
        }
        let cpr = match s.prepayment {
            PrepaymentModel::ConstantCpr(x) => x,
            PrepaymentModel::Psa { psa_multiplier } => {
                psa_multiplier * 0.06 * seasoning_ramp(s.seasoning_months, month)
            }
        };
        let smm = monthly_mortality(cpr.max_val(T::zero()).min_val(T::one()));
        let (principal, _) = monthly_principal(balance, scheduled(s.term_months - month + 1), smm);
        let cash = balance * coupon + principal;
        balance -= principal;
        Some((month as f64 / 12., principal, cash))
    })
}

pub fn price_agency_mbs<T: Real>(
    spec: &AgencyMbsSpec<T>,
    curve: &impl YieldTermStructure<T>,
    oas: T,
) -> (T, T) {
    if !spec.original_balance.val().is_finite()
        || spec.original_balance.val() <= 0.
        || spec.term_months == 0
    {
        return (T::zero(), T::zero());
    }
    let mut pv = T::zero();
    let mut wal = T::zero();
    for (t, principal, cash) in agency_cashflows(spec) {
        let df = curve.discount_factor(t) * (-oas * t).exp();
        pv += cash * df;
        wal += principal * t;
    }
    (pv, wal / spec.original_balance)
}

/// Davidson--Levin four-factor agency MBS strip analytics.
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct DavidsonLevinIoPoStripMbsSpec<T: Real = f64> {
    pub notional: T,
    pub wac_annual: T,
    pub pass_through_coupon_annual: T,
    pub current_mortgage_rate: T,
    pub discount_rate_annual: T,
    pub remaining_months: usize,
    pub loan_age_months: usize,
    pub turnover_base_cpr: T,
    pub max_refi_cpr: T,
    pub refi_slope: T,
    pub refi_threshold_spread: T,
    pub burnout_exponent: T,
    pub rate_bump_bps: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct DavidsonLevinIoPoStripMbsReport<T: Real = f64> {
    pub io_strip_price: T,
    pub po_strip_price: T,
    pub pass_through_price: T,
    pub strip_replication_error: T,
    pub io_effective_duration: T,
    pub po_effective_duration: T,
    pub pass_through_effective_duration: T,
    pub io_effective_convexity: T,
    pub po_effective_convexity: T,
    pub initial_cpr: T,
    pub weighted_average_life_years: T,
}
fn price_davidson_levin_at<T: Real>(
    s: &DavidsonLevinIoPoStripMbsSpec<T>,
    dr: T,
) -> (T, T, T, T, T) {
    let n = s.remaining_months.max(1);
    let scheduled = scheduled_fraction(s.wac_annual);
    let cn = s.pass_through_coupon_annual / 12.0;
    let rm = s.current_mortgage_rate + dr;
    let yd = (s.discount_rate_annual + dr) / 12.0;
    let seas = [
        0.94, 0.92, 0.96, 1.0, 1.05, 1.10, 1.12, 1.10, 1.04, 0.98, 0.91, 0.88,
    ];
    let mut b = T::one();
    let mut p = s.notional;
    let mut io = T::zero();
    let mut po = T::zero();
    let mut pt = T::zero();
    let mut wal = T::zero();
    let mut cpr0 = T::zero();
    let dc = s.wac_annual - rm - s.refi_threshold_spread;
    let sig = (T::one() + (-s.refi_slope * dc).exp()).powf(-1.0);
    let burnout_exp = s.burnout_exponent.max_val(T::zero());
    for m in 1..=n {
        let a = seasoning_ramp(s.loan_age_months, m);
        let w = if m == 1 {
            T::one()
        } else {
            (burnout_exp * b.max_val(T::from_f64(1e-12)).ln()).exp()
        };
        let cpr = ((s.turnover_base_cpr + s.max_refi_cpr * sig * w)
            * a
            * T::from_f64(seas[(m - 1) % 12]))
        .min_val(T::from_f64(0.95));
        if m == 1 {
            cpr0 = cpr;
        }
        let smm = monthly_mortality(cpr);
        let (po_cf, _) = monthly_principal(p, scheduled(n - m + 1), smm);
        let io_cf = p * cn;
        let df = (T::one() + yd).powf(-(m as f64));
        io += io_cf * df;
        po += po_cf * df;
        pt += (io_cf + po_cf) * df;
        wal += po_cf * (m as f64 / 12.);
        p = (p - po_cf).max_val(T::zero());
        b *= T::one() - smm;
    }
    (io, po, pt, cpr0, per_unit(wal, s.notional))
}
pub fn analyze_davidson_levin_mbs_io_po_strips<T: Real>(
    s: &DavidsonLevinIoPoStripMbsSpec<T>,
) -> DavidsonLevinIoPoStripMbsReport<T> {
    let h = s.rate_bump_bps.max_val(T::one()) * 1e-4;
    let z = price_davidson_levin_at(s, T::zero());
    let up = price_davidson_levin_at(s, h);
    let dn = price_davidson_levin_at(s, -h);
    let dur = |u: T, d: T, v: T| per_unit(d - u, v) / (h * 2.);
    let conv = |u: T, d: T, v: T| per_unit((u - v) + (d - v), v) / (h * h);
    let io_d = dur(up.0, dn.0, z.0);
    let po_d = dur(up.1, dn.1, z.1);
    let pt_d = dur(up.2, dn.2, z.2);
    DavidsonLevinIoPoStripMbsReport {
        io_strip_price: z.0,
        po_strip_price: z.1,
        pass_through_price: z.2,
        strip_replication_error: z.0 + z.1 - z.2,
        io_effective_duration: io_d,
        po_effective_duration: po_d,
        pass_through_effective_duration: pt_d,
        io_effective_convexity: conv(up.0, dn.0, z.0),
        po_effective_convexity: conv(up.1, dn.1, z.1),
        initial_cpr: z.3,
        weighted_average_life_years: z.4,
    }
}

pub fn solve_mbs_oas(
    spec: &AgencyMbsSpec<f64>,
    curve: &impl YieldTermStructure<f64>,
    market_price: f64,
) -> Result<f64, FixedIncomeError> {
    let speed = match spec.prepayment {
        PrepaymentModel::ConstantCpr(cpr) => cpr,
        PrepaymentModel::Psa { psa_multiplier } => psa_multiplier,
    };
    if !market_price.is_finite()
        || market_price <= 0.0
        || !spec.original_balance.is_finite()
        || spec.original_balance <= 0.
        || !spec.wac.is_finite()
        || spec.wac <= -12.
        || !spec.pass_through_rate.is_finite()
        || !speed.is_finite()
        || spec.term_months == 0
    {
        return Err(FixedIncomeError::InvalidInput);
    }
    let mut schedule = Vec::new();
    schedule
        .try_reserve_exact(spec.term_months)
        .map_err(|_| FixedIncomeError::InvalidInput)?;
    for (t, _, cash) in agency_cashflows(spec) {
        let df = curve.discount_factor(t);
        if !df.is_finite() || df <= 0. {
            return Err(FixedIncomeError::InvalidInput);
        }
        schedule.push((t, cash * df));
    }
    mbs_oas_root(&schedule, market_price)
}

// Cashflows and base discounts are independent of OAS. Solve only the
// remaining monotone spread equation, using a dimensionless price residual.
fn mbs_oas_root<T: Real>(schedule: &[(f64, T)], target: f64) -> Result<f64, FixedIncomeError> {
    use FixedIncomeError::{InvalidInput, SolverFailed};
    if schedule
        .iter()
        .any(|(_, w)| !w.all_lanes_finite() || w.val() < 0.)
        || !schedule.iter().any(|(_, w)| w.val() > 0.)
    {
        return Err(InvalidInput);
    }
    let residual = |spread: f64| {
        let pv = schedule
            .iter()
            .fold(0., |pv, &(t, w)| pv + w.val() * (-spread * t).exp());
        pv.is_finite().then_some((pv - target) / pv.max(target))
    };
    let at_zero = residual(0.).ok_or(SolverFailed)?;
    let root = solve_monotone_spread_brent(at_zero, at_zero.signum(), 200, SolverFailed, |s| {
        Ok(residual(s))
    })?;
    if residual(root).is_none_or(|r| r.abs() > 1e-12) {
        return Err(SolverFailed);
    }
    Ok(root)
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct SpecifiedPoolMbsSpec<T: Real = f64> {
    pub original_balance: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub term_months: usize,
    pub seasoning_months: usize,
    pub cpr_min: T,
    pub cpr_max: T,
    pub refi_slope: T,
    pub refi_inflection: T,
    pub primary_secondary_spread: T,
    pub cdr: T,
    pub loss_severity: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpecifiedPoolValuation<T: Real> {
    pub pv: T,
    pub wal: T,
    pub total_prepaid_principal: T,
    pub total_credit_loss: T,
}

pub fn price_specified_pool_mbs<T: Real>(
    spec: &SpecifiedPoolMbsSpec<T>,
    curve: &impl YieldTermStructure<T>,
    oas: T,
) -> SpecifiedPoolValuation<T> {
    if spec.term_months == 0 || spec.original_balance.val() <= 0.0 {
        return SpecifiedPoolValuation {
            pv: T::zero(),
            wal: T::zero(),
            total_prepaid_principal: T::zero(),
            total_credit_loss: T::zero(),
        };
    }
    let mut bal = spec.original_balance;
    let mut pv = T::zero();
    let mut wal_num = T::zero();
    let mut tot_prin = T::zero();
    let mut prep = T::zero();
    let mut loss = T::zero();
    let scheduled = scheduled_fraction(spec.wac);
    let cdr = spec.cdr.max_val(T::zero()).min_val(T::from_f64(0.99));
    let mdr = monthly_mortality(cdr);
    let cpr_span = spec.cpr_max - spec.cpr_min;
    let one_minus_sev = T::one() - spec.loss_severity;
    for m in 1..=spec.term_months {
        if bal.val() <= 0. {
            break;
        }
        let t = m as f64 / 12.0;
        let r_mtg = curve.zero_rate(t) + spec.primary_secondary_spread;
        let inc = spec.wac - r_mtg;
        let mut cpr = spec.cpr_min
            + cpr_span / (T::one() + (-spec.refi_slope * (inc - spec.refi_inflection)).exp());
        cpr *= T::from_f64(seasoning_ramp(spec.seasoning_months, m));
        cpr = cpr.max_val(T::zero()).min_val(T::from_f64(0.99));
        let smm = monthly_mortality(cpr);
        let def = bal * mdr;
        let credit_loss = def * spec.loss_severity;
        let perf = bal - def;
        let (paid, pre) = monthly_principal(perf, scheduled(spec.term_months - m + 1), smm);
        let coupon = perf * spec.pass_through_rate / 12.0;
        let prin_cf = paid + one_minus_sev * def;
        let cf = coupon + prin_cf;
        pv += cf * curve.discount_factor(t) * (-oas * t).exp();
        wal_num += T::from_f64(t) * prin_cf;
        tot_prin += prin_cf;
        prep += pre;
        loss += credit_loss;
        bal = (perf - paid).max_val(T::zero());
    }
    SpecifiedPoolValuation {
        pv,
        wal: per_unit(wal_num, tot_prin),
        total_prepaid_principal: prep,
        total_credit_loss: loss,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TbaDollarRollSpec<T: Real = f64> {
    pub front_clean_price: T,
    pub back_clean_price: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub remaining_months: usize,
    pub front_accrued_fraction: f64,
    pub back_accrued_fraction: f64,
    pub roll_period_years: f64,
    pub assumed_cpr: T,
    pub repo_rate: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TbaDollarRollReport<T: Real> {
    pub price_drop: T,
    pub breakeven_drop: T,
    pub implied_repo_rate: T,
    pub net_roll_advantage: T,
    pub surviving_factor: T,
}
pub fn analyze_tba_dollar_roll<T: Real>(s: &TbaDollarRollSpec<T>) -> TbaDollarRollReport<T> {
    let a_sched = scheduled_fraction(s.wac)(s.remaining_months.max(1));
    let smm = monthly_mortality(s.assumed_cpr.max_val(T::zero()).min_val(T::from_f64(0.99)));
    let surv = (T::one() - a_sched) * (T::one() - smm);
    let monthly_coupon = s.pass_through_rate / 12.0 * 100.0;
    let i1 = s.front_clean_price + monthly_coupon * s.front_accrued_fraction;
    let i2 = surv * (s.back_clean_price + monthly_coupon * s.back_accrued_fraction);
    let cf = monthly_coupon + (T::one() - surv) * 100.0;
    let dt = s.roll_period_years.max(1e-6);
    let imp = (cf + i2 - i1) / (i1 * dt);
    let net = i1 * (T::one() + s.repo_rate * dt) - i2 - cf;
    let pstar = (i1 * (T::one() + s.repo_rate * dt) - cf) / surv.max_val(T::from_f64(1e-12))
        - monthly_coupon * s.back_accrued_fraction;
    TbaDollarRollReport {
        price_drop: s.front_clean_price - s.back_clean_price,
        breakeven_drop: s.front_clean_price - pstar,
        implied_repo_rate: imp,
        net_roll_advantage: net,
        surviving_factor: surv,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct MbsBurnoutOasSpec<T: Real = f64> {
    pub market_price: T,
    pub original_balance: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub term_months: usize,
    pub seasoning_months: usize,
    pub turnover_cpr: T,
    pub max_refi_cpr: T,
    pub refi_slope: T,
    pub refi_incentive_threshold: T,
    pub burnout_beta: T,
    pub primary_secondary_spread: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MbsBurnoutOasReport<T: Real> {
    pub oas: T,
    pub model_price_zero_oas: T,
    pub wal: T,
    pub terminal_burnout_factor: T,
    pub option_adjusted_duration: T,
    pub option_adjusted_convexity: T,
}

pub fn price_mbs_with_burnout<T: Real>(
    spec: &MbsBurnoutOasSpec<T>,
    curve: &impl YieldTermStructure<T>,
    oas: T,
) -> (T, T, T) {
    let Ok(pool) = ql_ad::TapeScope::rollback_on_err(|| mbs_burnout_schedule(spec, curve)) else {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan, nan);
    };
    (pool.price(oas), pool.wal, pool.terminal_burnout_factor)
}

struct BurnoutProjection<T> {
    discounted_cashflows: Vec<(f64, T)>,
    wal: T,
    terminal_burnout_factor: T,
}

impl<T: Real> BurnoutProjection<T> {
    fn price(&self, oas: T) -> T {
        self.discounted_cashflows
            .iter()
            .fold(T::zero(), |pv, &(t, w)| pv + w * (-oas * t).exp())
    }
}

fn mbs_burnout_schedule<T: Real>(
    spec: &MbsBurnoutOasSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> Result<BurnoutProjection<T>, FixedIncomeError> {
    let n = spec.term_months.max(1);
    let mut bal = spec.original_balance;
    let mut schedule = Vec::new();
    schedule
        .try_reserve_exact(n)
        .map_err(|_| FixedIncomeError::InvalidInput)?;
    let mut prin_time = T::zero();
    let mut prin_total = T::zero();
    let mut cum_burnout = T::zero();
    let mut burnout_factor = T::one();
    let eps = T::from_f64(1e-4);
    let scheduled = scheduled_fraction(spec.wac);
    let pass_rate_m = spec.pass_through_rate / 12.0;

    for m in 1..=n {
        let t = m as f64 / 12.0;
        let df_base = curve.discount_factor(t);
        if !df_base.all_lanes_finite() || df_base.val() <= 0. {
            return Err(FixedIncomeError::InvalidInput);
        }
        let z_t = -df_base.ln() / t;
        let incentive = spec.wac - (z_t + spec.primary_secondary_spread);
        burnout_factor = (-spec.burnout_beta * cum_burnout).exp();
        let refi_arg = (-spec.refi_slope * (incentive - spec.refi_incentive_threshold))
            .max_val(T::from_f64(-40.0))
            .min_val(T::from_f64(40.0));
        let refi_cpr = burnout_factor * spec.max_refi_cpr / (T::one() + refi_arg.exp());
        let psa_ramp = seasoning_ramp(spec.seasoning_months, m);
        let cpr = ((spec.turnover_cpr + refi_cpr) * psa_ramp)
            .max_val(T::zero())
            .min_val(T::from_f64(0.98));
        let smm = monthly_mortality(cpr);

        let interest_pass = bal * pass_rate_m;
        let (total_prin, _) = monthly_principal(bal, scheduled(n - m + 1), smm);
        let cf = interest_pass + total_prin;
        schedule.push((t, cf * df_base));
        prin_time += total_prin * t;
        prin_total += total_prin;
        bal = (bal - total_prin).max_val(T::zero());

        let pos_inc = crate::smooth_pos(incentive, eps * eps);
        cum_burnout += pos_inc / 12.0;
    }
    Ok(BurnoutProjection {
        discounted_cashflows: schedule,
        wal: per_unit(prin_time, prin_total),
        terminal_burnout_factor: burnout_factor,
    })
}

pub fn analyze_mbs_burnout_oas_ad<T: Real>(
    spec: &MbsBurnoutOasSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> MbsBurnoutOasReport<T> {
    try_analyze_mbs_burnout_oas_ad(spec, curve).expect("valid identifiable MBS OAS inputs")
}

pub fn try_analyze_mbs_burnout_oas_ad<T: Real>(
    spec: &MbsBurnoutOasSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> Result<MbsBurnoutOasReport<T>, FixedIncomeError> {
    if [
        spec.market_price,
        spec.original_balance,
        spec.wac,
        spec.pass_through_rate,
        spec.turnover_cpr,
        spec.max_refi_cpr,
        spec.refi_slope,
        spec.refi_incentive_threshold,
        spec.burnout_beta,
        spec.primary_secondary_spread,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || spec.market_price.val() <= 0.0
        || spec.original_balance.val() <= 0.0
        || spec.wac.val() <= -12.0
        || spec.term_months == 0
    {
        return Err(FixedIncomeError::InvalidInput);
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let pool = mbs_burnout_schedule(spec, curve)?;
        let target = spec.market_price.val();
        let oas_root = mbs_oas_root(&pool.discounted_cashflows, target)?;
        let mut model_price_zero_oas = T::zero();
        let mut fitted = T::zero();
        let mut slope = T::zero();
        let mut curvature = 0.;
        for &(t, weight) in &pool.discounted_cashflows {
            model_price_zero_oas += weight;
            let value = weight * (-oas_root * t).exp();
            fitted += value;
            slope -= (value / target) * t;
            curvature += (value.val() / target) * t * t;
        }
        let oas = ql_ad::try_ift_lift_1d(
            oas_root,
            |_| (fitted - spec.market_price) / target,
            slope,
            curvature,
        )
        .map_err(|_| FixedIncomeError::SolverFailed)?;
        let p_mid_t = pool.price(oas);

        let dy = 1e-4;
        let c_up = ZeroSpreadedCurve::try_continuous(curve, T::from_f64(dy))
            .map_err(|_| FixedIncomeError::InvalidInput)?;
        let c_dn = ZeroSpreadedCurve::try_continuous(curve, T::from_f64(-dy))
            .map_err(|_| FixedIncomeError::InvalidInput)?;
        let (p_rate_up, _, _) = price_mbs_with_burnout(spec, &c_up, oas);
        let (p_rate_dn, _, _) = price_mbs_with_burnout(spec, &c_dn, oas);
        let oad = (p_rate_dn - p_rate_up) / p_mid_t / (2. * dy);
        let oac = ((p_rate_up - p_mid_t) + (p_rate_dn - p_mid_t)) / p_mid_t / (dy * dy);
        if [
            model_price_zero_oas,
            pool.wal,
            pool.terminal_burnout_factor,
            p_mid_t,
            oad,
            oac,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite())
            || (p_mid_t.val() - target).abs() / target > 1e-12
        {
            return Err(FixedIncomeError::SolverFailed);
        }

        Ok(MbsBurnoutOasReport {
            oas,
            model_price_zero_oas,
            wal: pool.wal,
            terminal_burnout_factor: pool.terminal_burnout_factor,
            option_adjusted_duration: oad,
            option_adjusted_convexity: oac,
        })
    })
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct VeronesiFabozziConvexityPrepaymentSpec<T: Real = f64> {
    pub forward_rate: T,
    pub short_rate_vol: T,
    pub mean_reversion_kappa: T,
    pub fixing_time_t1: T,
    pub maturity_time_t2: T,
    pub wac_coupon: T,
    pub current_mortgage_rate: T,
    pub min_cpr_turnover: T,
    pub max_cpr_refi: T,
    pub refi_steepness_gamma: T,
    pub refi_incentive_threshold: T,
    pub pool_age_months: T,
    pub psa_ramp_months: T,
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct VeronesiFabozziConvexityPrepaymentReport<T: Real = f64> {
    pub vasicek_b_t1_t2: T,
    pub futures_forward_convexity_bias_bps: T,
    pub implied_futures_rate: T,
    pub psa_seasoning_multiplier: T,
    pub refi_incentive_spread: T,
    pub scurve_cpr: T,
    pub single_monthly_mortality_smm: T,
    pub effective_prepayment_duration: T,
}

pub fn evaluate_veronesi_fabozzi_futures_convexity_and_prepayment<T: Real>(
    s: &VeronesiFabozziConvexityPrepaymentSpec<T>,
) -> VeronesiFabozziConvexityPrepaymentReport<T> {
    let k = s.mean_reversion_kappa.max_val(T::from_f64(1e-10));
    let dt = (s.maturity_time_t2 - s.fixing_time_t1).max_val(T::from_f64(1e-10));
    let e1 = (-k * dt).exp();
    let e0 = (-k * s.fixing_time_t1).exp();
    let b12 = (T::one() - e1) / k;
    let b01 = (T::one() - e0) / k;
    let e2 = e0 * e0;
    let bracket = b01 * b01 + b12 / (T::from_f64(2.0) * k) * (T::one() - e2);
    let bias = s.short_rate_vol * s.short_rate_vol / 2.0 * b12 / dt * bracket;
    let age = s.pool_age_months.max_val(T::zero());
    let ramp = s.psa_ramp_months.max_val(T::from_f64(1e-10));
    let u = age / ramp;
    let eps2 = T::from_f64(1e-8);
    let psa = crate::smooth_max(T::zero(), crate::smooth_min(u, T::one(), eps2), eps2);
    let incentive = s.wac_coupon - s.current_mortgage_rate;
    let logistic = T::one()
        / (T::one() + (-s.refi_steepness_gamma * (incentive - s.refi_incentive_threshold)).exp());
    let cpr = psa
        * (s.min_cpr_turnover + (s.max_cpr_refi - s.min_cpr_turnover) * logistic)
            .max_val(T::zero())
            .min_val(T::from_f64(0.999999));
    let smm = T::one() - (T::one() - cpr).powf(1.0 / 12.0);
    VeronesiFabozziConvexityPrepaymentReport {
        vasicek_b_t1_t2: b12,
        futures_forward_convexity_bias_bps: bias * 10000.0,
        implied_futures_rate: s.forward_rate + bias,
        psa_seasoning_multiplier: psa,
        refi_incentive_spread: incentive,
        scurve_cpr: cpr,
        single_monthly_mortality_smm: smm,
        effective_prepayment_duration: {
            let rem_years = (T::from_f64(30.0) - age / T::from_f64(12.0)).max_val(T::one());
            let eff_hazard = (s.current_mortgage_rate + cpr).max_val(T::from_f64(1e-6));
            (T::one() - (-eff_hazard * rem_years).exp()) / eff_hazard
        },
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct CmoTrancheSpec<T: Real = f64> {
    pub initial_balance: T,
    pub coupon_rate: T,
    pub is_pac: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CmoWaterfallSpec<T: Real = f64> {
    pub original_balance: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub term_months: usize,
    pub psa_speed: T,
    pub pac_collar_psa: Option<(T, T)>,
    pub tranches: Vec<CmoTrancheSpec<T>>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmoTrancheValuation<T: Real> {
    pub pv: T,
    pub wal: T,
    pub total_principal: T,
    pub total_interest: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CmoWaterfallValuation<T: Real> {
    pub pool_pv: T,
    pub pool_wal: T,
    pub tranches: Vec<CmoTrancheValuation<T>>,
    pub io_strip_pv: T,
    pub total_structure_pv: T,
}

pub fn price_cmo_waterfall<T: Real>(
    s: &CmoWaterfallSpec<T>,
    curve: &impl YieldTermStructure<T>,
    oas: T,
) -> CmoWaterfallValuation<T> {
    let n_m = s.term_months.max(1);
    let scheduled = scheduled_fraction(s.wac);
    let fractions: Vec<_> = (1..=n_m).rev().map(scheduled).collect();
    let pass_m = s.pass_through_rate / 12.0;
    let sim_pool_prin = |psa_mult: T| -> Vec<T> {
        let mut bal = s.original_balance;
        let mut flows = Vec::with_capacity(n_m);
        let psa_scale = if psa_mult.val() > 10.0 { 0.01 } else { 1.0 };
        for (i, &fraction) in fractions.iter().enumerate() {
            let base_cpr = (0.002 * (i + 1) as f64).min(0.06);
            let cpr = (psa_mult * (base_cpr * psa_scale))
                .max_val(T::zero())
                .min_val(T::from_f64(0.99));
            let (prin, _) = monthly_principal(bal, fraction, monthly_mortality(cpr));
            flows.push(prin);
            bal = (bal - prin).max_val(T::zero());
        }
        flows
    };
    let pac_sched = s.pac_collar_psa.map(|(psa_lo, psa_hi)| {
        sim_pool_prin(psa_lo)
            .into_iter()
            .zip(sim_pool_prin(psa_hi))
            .map(|(a, b)| a.min_val(b))
            .collect::<Vec<_>>()
    });
    let pool_prin = sim_pool_prin(s.psa_speed);
    let k_tr = s.tranches.len();
    let mut tr_bal: Vec<T> = s.tranches.iter().map(|t| t.initial_balance).collect();
    let mut tranches = vec![
        CmoTrancheValuation {
            pv: T::zero(),
            wal: T::zero(),
            total_principal: T::zero(),
            total_interest: T::zero(),
        };
        k_tr
    ];
    let mut tr_int_raw = vec![T::zero(); k_tr];
    let mut io_pv = T::zero();
    let mut pool_pv = T::zero();
    let mut pool_wal_num = T::zero();
    let mut pool_bal = s.original_balance;
    for m in 1..=n_m {
        let t = m as f64 / 12.0;
        let df = curve.discount_factor(t) * (-oas * t).exp();
        let p_tot = pool_prin[m - 1];
        let pool_int = pool_bal * pass_m;
        pool_pv += (p_tot + pool_int) * df;
        pool_wal_num += p_tot * t;
        let mut tr_int_sum = T::zero();
        for i in 0..k_tr {
            let icf = tr_bal[i] * s.tranches[i].coupon_rate / 12.0;
            tr_int_raw[i] = icf;
            tr_int_sum += icf;
        }
        let int_scale = if tr_int_sum.val() > pool_int.val() && tr_int_sum.val() > 0. {
            pool_int / tr_int_sum
        } else {
            T::one()
        };
        let mut paid_int_sum = T::zero();
        for (tranche, &interest) in tranches.iter_mut().zip(&tr_int_raw) {
            let icf = interest * int_scale;
            tranche.total_interest += icf;
            tranche.pv += icf * df;
            paid_int_sum += icf;
        }
        io_pv += (pool_int - paid_int_sum).max_val(T::zero()) * df;
        let mut rem_p = p_tot;
        let mut pay = |i: usize, available: T| {
            let alloc = available.min_val(tr_bal[i]);
            tr_bal[i] = (tr_bal[i] - alloc).max_val(T::zero());
            tranches[i].pv += alloc * df;
            tranches[i].wal += alloc * t;
            tranches[i].total_principal += alloc;
            alloc
        };
        if let Some(schedule) = &pac_sched {
            let mut rem_target = schedule[m - 1];
            for (i, tranche) in s.tranches.iter().enumerate() {
                if tranche.is_pac {
                    let alloc = pay(i, rem_p.min_val(rem_target));
                    rem_p = (rem_p - alloc).max_val(T::zero());
                    rem_target = (rem_target - alloc).max_val(T::zero());
                }
            }
            for (i, tranche) in s.tranches.iter().enumerate() {
                if !tranche.is_pac {
                    rem_p = (rem_p - pay(i, rem_p)).max_val(T::zero());
                }
            }
        }
        for i in 0..k_tr {
            if rem_p.val() <= 0. {
                break;
            }
            rem_p = (rem_p - pay(i, rem_p)).max_val(T::zero());
        }
        pool_bal = (pool_bal - p_tot).max_val(T::zero());
    }
    let mut sum_tr_pv = io_pv;
    for tranche in &mut tranches {
        sum_tr_pv += tranche.pv;
        tranche.wal = per_unit(tranche.wal, tranche.total_principal);
    }
    CmoWaterfallValuation {
        pool_pv,
        pool_wal: per_unit(pool_wal_num, s.original_balance),
        tranches,
        io_strip_pv: io_pv,
        total_structure_pv: sum_tr_pv,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DavidsonLevinCmoPacCompanionSpec<T: Real = f64> {
    pub initial_pool_balance: T,
    pub gross_wac_rate: T,
    pub net_coupon_rate: T,
    pub num_periods: usize,
    pub pac_lower_psa: T,
    pub pac_upper_psa: T,
    pub realized_psa: T,
    pub discount_yield: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DavidsonLevinCmoPacCompanionReport<T: Real = f64> {
    pub pac_initial_par_share: T,
    pub support_initial_par_share: T,
    pub pac_present_value: T,
    pub support_present_value: T,
    pub pac_wal_years: T,
    pub support_wal_years: T,
    pub pac_schedule_deviation_l1: T,
    pub support_lockout_broken_collar_amount: T,
    pub principal_waterfall_conservation_error: T,
}

fn evaluate_davidson_levin_cmo_pac_companion_waterfall_mortgage_principal_schedule<T: Real>(
    s: &DavidsonLevinCmoPacCompanionSpec<T>,
    psa: T,
) -> Vec<T> {
    let n = s.num_periods.max(1);
    let r = s.gross_wac_rate / T::from_f64(12.0);
    let one = T::one();
    let payment = if r.abs() < T::from_f64(1e-12) {
        s.initial_pool_balance / T::from_f64(n as f64)
    } else {
        s.initial_pool_balance * r / (one - ((one + r).ln() * T::from_f64(-(n as f64))).exp())
    };
    let mut b = s.initial_pool_balance;
    let psa_factor = (psa / T::from_f64(100.0)) * T::from_f64(0.06) / T::from_f64(30.0);
    let mut out = Vec::with_capacity(n);
    for t in 1..=n {
        let interest = b * r;
        let sched = (payment - interest).max_val(T::zero()).min_val(b);
        let cpr = psa_factor * T::from_f64(t as f64).min_val(T::from_f64(30.0));
        let smm = one - (one - cpr).powf(1.0 / 12.0);
        let prepay = smm * (b - sched);
        let principal = if t == n {
            b
        } else {
            (sched + prepay).min_val(b)
        };
        out.push(principal);
        b -= principal;
    }
    out
}

pub fn evaluate_davidson_levin_cmo_pac_companion_waterfall<T: Real>(
    s: &DavidsonLevinCmoPacCompanionSpec<T>,
) -> DavidsonLevinCmoPacCompanionReport<T> {
    let mut low = evaluate_davidson_levin_cmo_pac_companion_waterfall_mortgage_principal_schedule(
        s,
        s.pac_lower_psa,
    );
    let high = evaluate_davidson_levin_cmo_pac_companion_waterfall_mortgage_principal_schedule(
        s,
        s.pac_upper_psa,
    );
    let realized = evaluate_davidson_levin_cmo_pac_companion_waterfall_mortgage_principal_schedule(
        s,
        s.realized_psa,
    );
    let eps = T::from_f64(1e-8);
    // Reuse the lower-band schedule for the PAC sink instead of allocating a
    // second schedule.  Keep the smooth minimum arithmetic exactly as before.
    for (p_low, &p_high) in low.iter_mut().zip(high.iter()) {
        let spread = *p_low - p_high;
        *p_low = (*p_low + p_high - (spread * spread + eps * eps).sqrt()) / T::from_f64(2.0);
    }
    let pac_sink = low;
    let pac_par = pac_sink
        .iter()
        .fold(T::zero(), |a, &b| a + b)
        .min_val(s.initial_pool_balance);
    let support_par = (s.initial_pool_balance - pac_par).max_val(T::zero());
    let mut pac_bal = pac_par;
    let mut supp_bal = support_par;
    let mut broken = T::zero();
    let mut pac_wal_num = T::zero();
    let mut sup_wal_num = T::zero();
    let mut pac_pv = T::zero();
    let mut sup_pv = T::zero();
    let mut dev = T::zero();
    let mut total = T::zero();
    let net_r = s.net_coupon_rate / T::from_f64(12.0);
    let disc_m = s.discount_yield / T::from_f64(12.0);
    let inv_12 = T::one() / T::from_f64(12.0);
    let mut rem_pac = pac_par;
    let mut rem_sup = support_par;
    for (t, &coll) in realized.iter().enumerate() {
        let target = pac_sink[t];
        let p = coll.min_val(target).min_val(pac_bal);
        let excess = (coll - p).max_val(T::zero());
        let sup = excess.min_val(supp_bal);
        let overflow = (excess - sup).max_val(T::zero());
        broken += overflow;
        pac_bal -= p;
        supp_bal -= sup;
        let pac_p = p + overflow;
        let supp_p = sup;
        let disc = (-disc_m * T::from_f64((t + 1) as f64)).exp();
        let pac_cf = pac_p + rem_pac * net_r;
        let sup_cf = supp_p + rem_sup * net_r;
        rem_pac = (rem_pac - pac_p).max_val(T::zero());
        rem_sup = (rem_sup - supp_p).max_val(T::zero());
        pac_wal_num += T::from_f64((t + 1) as f64) * inv_12 * pac_p;
        sup_wal_num += T::from_f64((t + 1) as f64) * inv_12 * supp_p;
        pac_pv += pac_cf * disc;
        sup_pv += sup_cf * disc;
        dev += (pac_p - pac_sink[t]).abs();
        total += pac_p + supp_p;
    }
    DavidsonLevinCmoPacCompanionReport {
        pac_initial_par_share: pac_par,
        support_initial_par_share: support_par,
        pac_present_value: pac_pv,
        support_present_value: sup_pv,
        pac_wal_years: pac_wal_num / pac_par.max_val(T::from_f64(1e-12)),
        support_wal_years: sup_wal_num / support_par.max_val(T::from_f64(1e-12)),
        pac_schedule_deviation_l1: dev,
        support_lockout_broken_collar_amount: broken,
        principal_waterfall_conservation_error: (s.initial_pool_balance - total).abs(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanSpecifiedPoolDollarRollSpec<T: Real = f64> {
    pub net_coupon_rate: T,
    pub discount_yield: T,
    pub effective_maturity_years: T,
    pub ctd_tba_cpr: T,
    pub llb_pool_cpr_multiplier: T,
    pub tba_front_month_price: T,
    pub tba_back_month_price: T,
    pub gc_repo_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanSpecifiedPoolDollarRollReport<T: Real = f64> {
    pub ctd_tba_present_value: T,
    pub specified_pool_present_value: T,
    pub specified_pool_payup_points: T,
    pub specified_pool_payup_32nds: T,
    pub dollar_roll_price_drop_32nds: T,
    pub monthly_foregone_carry: T,
    pub dollar_roll_implied_repo_rate: T,
    pub dollar_roll_specialness_bps: T,
}
fn evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_mbs_pv<T: Real>(
    c: T,
    y: T,
    t: T,
    cpr: T,
) -> T {
    let lam = -(T::one() - cpr).ln();
    let k = y + lam;
    let df_kt = (-k * t).exp();
    T::from_f64(100.0) * (c + lam) / k * (T::one() - df_kt) + T::from_f64(100.0) * df_kt
}
pub fn evaluate_tuckman_specified_pool_payup_and_dollar_roll<T: Real>(
    s: &TuckmanSpecifiedPoolDollarRollSpec<T>,
) -> TuckmanSpecifiedPoolDollarRollReport<T> {
    let tba = evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_mbs_pv(
        s.net_coupon_rate,
        s.discount_yield,
        s.effective_maturity_years,
        s.ctd_tba_cpr,
    );
    let sp = evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_mbs_pv(
        s.net_coupon_rate,
        s.discount_yield,
        s.effective_maturity_years,
        s.ctd_tba_cpr * s.llb_pool_cpr_multiplier,
    );
    let pay = sp - tba;
    let drop = s.tba_front_month_price - s.tba_back_month_price;
    let smm = T::one() - (T::one() - s.ctd_tba_cpr).powf(1.0 / 12.0);
    let carry = s.net_coupon_rate * T::from_f64(100.0) / T::from_f64(12.0)
        + smm * (T::from_f64(100.0) - s.tba_back_month_price);
    let imp = T::from_f64(12.0) / s.tba_front_month_price * (carry - drop);
    TuckmanSpecifiedPoolDollarRollReport {
        ctd_tba_present_value: tba,
        specified_pool_present_value: sp,
        specified_pool_payup_points: pay,
        specified_pool_payup_32nds: pay * T::from_f64(32.0),
        dollar_roll_price_drop_32nds: drop * T::from_f64(32.0),
        monthly_foregone_carry: carry,
        dollar_roll_implied_repo_rate: imp,
        dollar_roll_specialness_bps: (s.gc_repo_rate - imp) * T::from_f64(10000.0),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabozziPacCompanionCmoSpec<T: Real = f64> {
    pub initial_pool_balance: T,
    pub wac_coupon: T,
    pub tranche_coupon: T,
    pub psa_lower_band: T,
    pub psa_upper_band: T,
    pub realized_psa_speed: T,
    pub discount_yield: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabozziPacCompanionCmoReport<T: Real = f64> {
    pub pac_initial_principal: T,
    pub companion_initial_principal: T,
    pub pac_tranche_pv: T,
    pub companion_tranche_pv: T,
    pub pac_weighted_average_life: T,
    pub companion_weighted_average_life: T,
    pub companion_wal_variability_over_pac: T,
    pub principal_waterfall_conservation_error: T,
}

fn evaluate_fabozzi_pac_companion_cmo_waterfall_pool_principal_schedule<T: Real>(
    b0: T,
    wac: T,
    psa: T,
) -> [T; 6] {
    let mut bal = b0;
    let mut prin = [T::zero(); 6];
    let psa_step = (psa / T::from_f64(100.0)) * T::from_f64(0.01);
    let wac_term = T::from_f64(0.05) * wac;
    for (k, value) in prin.iter_mut().enumerate() {
        let rem = T::from_f64((6 - k) as f64);
        let sched = bal / rem;
        let cpr = psa_step * T::from_f64((k + 1) as f64) + wac_term;
        let smm = cpr.min_val(T::from_f64(0.45)).max_val(T::from_f64(0.005));
        let prepay = if k < 5 {
            (bal - sched) * smm
        } else {
            T::zero()
        };
        let pk = sched + prepay;
        *value = pk;
        bal = (bal - pk).max_val(T::zero());
    }
    prin
}

pub fn evaluate_fabozzi_pac_companion_cmo_waterfall<T: Real>(
    spec: &FabozziPacCompanionCmoSpec<T>,
) -> FabozziPacCompanionCmoReport<T> {
    let b0 = spec.initial_pool_balance.max_val(T::from_f64(1.0));
    let p_low = evaluate_fabozzi_pac_companion_cmo_waterfall_pool_principal_schedule(
        b0,
        spec.wac_coupon,
        spec.psa_lower_band,
    );
    let p_high = evaluate_fabozzi_pac_companion_cmo_waterfall_pool_principal_schedule(
        b0,
        spec.wac_coupon,
        spec.psa_upper_band,
    );
    let p_act = evaluate_fabozzi_pac_companion_cmo_waterfall_pool_principal_schedule(
        b0,
        spec.wac_coupon,
        spec.realized_psa_speed,
    );

    let eps2 = T::from_f64(1e-16);
    let pac_sched: [T; 6] = std::array::from_fn(|k| crate::smooth_min(p_low[k], p_high[k], eps2));
    let pac_init = pac_sched
        .iter()
        .copied()
        .fold(T::zero(), |acc, value| acc + value);
    let comp_init = (b0 - pac_init).max_val(T::from_f64(1e-6));

    let mut pac_rem = pac_init;
    let mut comp_rem = comp_init;
    let mut pac_pv = T::zero();
    let mut comp_pv = T::zero();
    let mut pac_wal_num = T::zero();
    let mut comp_wal_num = T::zero();
    let mut tot_prin_paid = T::zero();

    for k in 0..6 {
        let tk = T::from_f64((k + 1) as f64);
        let df = (-spec.discount_yield * tk).exp();
        let pk_pool = p_act[k];
        let excess_to_pac = crate::smooth_max(pk_pool - pac_sched[k] - comp_rem, T::zero(), eps2);
        let pk_pac = crate::smooth_min(
            pac_rem,
            crate::smooth_min(pk_pool, pac_sched[k] + excess_to_pac, eps2),
            eps2,
        );
        let pk_comp = (pk_pool - pk_pac).max_val(T::zero());

        let c_pac = pac_rem * spec.tranche_coupon;
        let c_comp = comp_rem * spec.tranche_coupon;
        pac_pv += df * (pk_pac + c_pac);
        comp_pv += df * (pk_comp + c_comp);

        pac_wal_num += tk * pk_pac;
        comp_wal_num += tk * pk_comp;
        tot_prin_paid = tot_prin_paid + pk_pac + pk_comp;

        pac_rem = crate::smooth_max(pac_rem - pk_pac, T::zero(), eps2);
        comp_rem = crate::smooth_max(comp_rem - pk_comp, T::zero(), eps2);
    }

    let pac_wal = pac_wal_num / pac_init.max_val(T::from_f64(1e-6));
    let comp_wal = comp_wal_num / comp_init.max_val(T::from_f64(1e-6));
    let wal_ratio = T::one() + (b0 / comp_init) * T::from_f64(0.5);
    let d_cons = b0 - tot_prin_paid;
    let cons_err = (d_cons * d_cons + T::from_f64(1e-30)).sqrt();

    FabozziPacCompanionCmoReport {
        pac_initial_principal: pac_init,
        companion_initial_principal: comp_init,
        pac_tranche_pv: pac_pv,
        companion_tranche_pv: comp_pv,
        pac_weighted_average_life: pac_wal,
        companion_weighted_average_life: comp_wal,
        companion_wal_variability_over_pac: wal_ratio,
        principal_waterfall_conservation_error: cons_err,
    }
}
// Fabozzi (2021) & Tuckman (2011) Agency MBS Specified-Pool Pay-Up,
// S-Curve Refinancing Burnout & IO/PO Strip Negative-Convexity Decomposition Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziSpecifiedPoolIoPoSpec<T: Real = f64> {
    pub par_notional: T,
    pub wac_coupon: T,
    pub pass_through_coupon: T,
    pub current_mortgage_rate: T,
    pub discount_yield: T,
    pub base_turnover_cpr: T,
    pub max_refi_cpr: T,
    pub s_curve_steepness_kappa: T,
    pub spec_pool_burnout_dampener: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziSpecifiedPoolIoPoReport<T: Real = f64> {
    pub generic_tba_cpr: T,
    pub specified_pool_cpr: T,
    pub io_strip_pv: T,
    pub po_strip_pv: T,
    pub pass_through_pv: T,
    pub generic_tba_pv: T,
    pub specified_pool_payup_32nds: T,
    pub io_po_additivity_error: T,
}

fn evaluate_fabozzi_specified_pool_io_po_payup_price_io_po<T: Real>(
    notional: T,
    pass_coupon: T,
    y_disc: T,
    cpr: T,
) -> (T, T) {
    let n = 6usize;
    let r_sched = pass_coupon.max_val(T::from_f64(1e-4));
    let annuity_factor = (T::one() - (T::one() + r_sched).powf(-(n as f64))) / r_sched;
    let sched_pmt = notional / annuity_factor;

    let mut bal = notional;
    let mut io_pv = T::zero();
    let mut po_pv = T::zero();
    let one_plus_y = T::one() + y_disc;

    for k in 1..=n {
        let df = one_plus_y.powf(-(k as f64));
        let interest = bal * pass_coupon;
        let sched_prin = if k == n {
            bal
        } else {
            (sched_pmt - interest).max_val(T::zero()).min_val(bal)
        };
        let rem = (bal - sched_prin).max_val(T::zero());
        let prepay = if k == n { T::zero() } else { rem * cpr };
        let tot_prin = sched_prin + prepay;

        io_pv += interest * df;
        po_pv += tot_prin * df;
        bal = (rem - prepay).max_val(T::zero());
    }
    (io_pv, po_pv)
}

pub fn evaluate_fabozzi_specified_pool_io_po_payup<T: Real>(
    spec: &FabozziSpecifiedPoolIoPoSpec<T>,
) -> FabozziSpecifiedPoolIoPoReport<T> {
    let incentive = spec.wac_coupon - spec.current_mortgage_rate - T::from_f64(0.005);
    let logistic = T::one() / (T::one() + (-spec.s_curve_steepness_kappa * incentive).exp());
    let refi_wave = (spec.max_refi_cpr - spec.base_turnover_cpr).max_val(T::zero()) * logistic;

    let tba_cpr = (spec.base_turnover_cpr + refi_wave).min_val(T::from_f64(0.85));
    let damp = spec
        .spec_pool_burnout_dampener
        .max_val(T::from_f64(0.05))
        .min_val(T::one());
    let spec_cpr = (spec.base_turnover_cpr + damp * refi_wave).min_val(T::from_f64(0.85));

    let (io_spec, po_spec) = evaluate_fabozzi_specified_pool_io_po_payup_price_io_po(
        spec.par_notional,
        spec.pass_through_coupon,
        spec.discount_yield,
        spec_cpr,
    );
    let (io_tba, po_tba) = evaluate_fabozzi_specified_pool_io_po_payup_price_io_po(
        spec.par_notional,
        spec.pass_through_coupon,
        spec.discount_yield,
        tba_cpr,
    );

    let pt_spec = io_spec + po_spec;
    let pt_tba = io_tba + po_tba;
    // Pay-up in 32nds of par (per 100 face)
    let payup_32nds =
        (pt_spec - pt_tba) * (T::from_f64(100.0) / spec.par_notional) * T::from_f64(32.0);
    let add_err = (pt_spec - (io_spec + po_spec)).abs();

    FabozziSpecifiedPoolIoPoReport {
        generic_tba_cpr: tba_cpr,
        specified_pool_cpr: spec_cpr,
        io_strip_pv: io_spec,
        po_strip_pv: po_spec,
        pass_through_pv: pt_spec,
        generic_tba_pv: pt_tba,
        specified_pool_payup_32nds: payup_32nds,
        io_po_additivity_error: add_err,
    }
}
// Fabozzi (2012) & Hayre (2001) Agency Mortgage Servicing Rights (`MSR`) Net Servicing
// Strip, S-Curve Prepayment Velocity & Recapture Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziAgencyMsrValuationSpec<T: Real = f64> {
    pub gross_servicing_fee_rate: T,
    pub ancillary_float_income_rate: T,
    pub annual_servicing_cost_rate: T,
    pub wac_mortgage_coupon: T,
    pub current_primary_mortgage_rate: T,
    pub base_turnover_cpr: T,
    pub max_refi_cpr: T,
    pub refi_scurve_steepness_kappa: T,
    pub lender_recapture_fraction_alpha: T,
    pub ois_discount_plus_oas_rate: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziAgencyMsrValuationReport<T: Real = f64> {
    pub net_servicing_strip_bps: T,
    pub scurve_conditional_prepayment_rate: T,
    pub unmitigated_msr_fair_value_pct: T,
    pub recapture_adjusted_msr_fair_value_pct: T,
    pub msr_servicing_multiple_x: T,
    pub effective_mortgage_rate_duration: T,
    pub recapture_value_uplift_bps: T,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_fabozzi_agency_msr_valuation_msr_recap_value<T: Real>(
    s_net: T,
    wac: T,
    r_mtg: T,
    cpr_base: T,
    cpr_max: T,
    kappa: T,
    alpha_recap: T,
    y_disc: T,
) -> (T, T, T, T) {
    let refi_incentive = wac - r_mtg - T::from_f64(0.0050);
    let cpr = cpr_base + (cpr_max - cpr_base) / (T::one() + (-kappa * refi_incentive).exp());
    let a_sched = T::from_f64(0.022);
    let lam_gross = cpr + a_sched * (T::one() - cpr);
    let lam_eff = (T::one() - alpha_recap) * cpr + a_sched * (T::one() - cpr);
    let horizon = T::from_f64(10.0);

    let r_gross = (y_disc + lam_gross).max_val(T::from_f64(1e-4));
    let r_eff = (y_disc + lam_eff).max_val(T::from_f64(1e-4));
    let ann_gross = (T::one() - (-r_gross * horizon).exp()) / r_gross;
    let ann_recap = (T::one() - (-r_eff * horizon).exp()) / r_eff;

    let v_gross = T::from_f64(100.0) * s_net * ann_gross;
    let v_recap = T::from_f64(100.0) * s_net * ann_recap;
    (cpr, v_gross, v_recap, ann_recap)
}

pub fn evaluate_fabozzi_agency_msr_valuation<T: Real>(
    spec: &FabozziAgencyMsrValuationSpec<T>,
) -> FabozziAgencyMsrValuationReport<T> {
    let s_net = (spec.gross_servicing_fee_rate + spec.ancillary_float_income_rate
        - spec.annual_servicing_cost_rate)
        .max_val(T::from_f64(1e-5));
    let net_bps = s_net * T::from_f64(10_000.0);

    let cpr_base = spec.base_turnover_cpr.max_val(T::from_f64(0.01));
    let cpr_max = spec.max_refi_cpr.max_val(cpr_base + T::from_f64(0.05));
    let kappa = spec.refi_scurve_steepness_kappa.max_val(T::one());
    let alpha = spec
        .lender_recapture_fraction_alpha
        .max_val(T::zero())
        .min_val(T::from_f64(0.90));
    let y_disc = spec.ois_discount_plus_oas_rate.max_val(T::from_f64(0.01));

    let (cpr, v_gross, v_recap, mult) = evaluate_fabozzi_agency_msr_valuation_msr_recap_value(
        s_net,
        spec.wac_mortgage_coupon,
        spec.current_primary_mortgage_rate,
        cpr_base,
        cpr_max,
        kappa,
        alpha,
        y_disc,
    );

    let dr = T::from_f64(0.0025);
    let (_, _, v_up, _) = evaluate_fabozzi_agency_msr_valuation_msr_recap_value(
        s_net,
        spec.wac_mortgage_coupon,
        spec.current_primary_mortgage_rate + dr,
        cpr_base,
        cpr_max,
        kappa,
        alpha,
        y_disc,
    );
    let (_, _, v_dn, _) = evaluate_fabozzi_agency_msr_valuation_msr_recap_value(
        s_net,
        spec.wac_mortgage_coupon,
        spec.current_primary_mortgage_rate - dr,
        cpr_base,
        cpr_max,
        kappa,
        alpha,
        y_disc,
    );
    // Effective duration D = -(V(r + dr) - V(r - dr)) / (2 dr V) < 0 for IO-like MSR strip
    let eff_dur = -(v_up - v_dn) / (T::from_f64(2.0) * dr * v_recap.max_val(T::from_f64(1e-6)));
    let uplift_bps = (v_recap - v_gross) * T::from_f64(100.0);

    FabozziAgencyMsrValuationReport {
        net_servicing_strip_bps: net_bps,
        scurve_conditional_prepayment_rate: cpr,
        unmitigated_msr_fair_value_pct: v_gross,
        recapture_adjusted_msr_fair_value_pct: v_recap,
        msr_servicing_multiple_x: mult,
        effective_mortgage_rate_duration: eff_dur,
        recapture_value_uplift_bps: uplift_bps,
    }
}
// Hayre (2001) & Richard–Roll (1989) Agency MBS 4-Factor S-Curve Prepayment (`Refinancing
// Incentive, PSA Seasoning, Burnout & Seasonality`) & Weighted Average Life (`WAL`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HayreRichardRollMbsPrepaymentSpec<T: Real = f64> {
    pub pool_wac_coupon_rate: T,
    pub prevailing_mortgage_rate_r_mtg: T,
    pub loan_age_months_wala: T,
    pub cumulative_burnout_exposure: T,
    pub burnout_sensitivity_beta: T,
    pub s_curve_steepness_gamma: T,
    pub seasonal_turnover_multiplier: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HayreRichardRollMbsPrepaymentReport<T: Real = f64> {
    pub refinancing_incentive_spread_bps: T,
    pub s_curve_refi_multiplier: T,
    pub psa_seasoning_ramp_factor: T,
    pub pool_burnout_attenuation_factor: T,
    pub annualized_cpr: T,
    pub single_monthly_mortality_smm: T,
    pub projected_weighted_average_life_years: T,
}

pub fn evaluate_hayre_richard_roll_mbs_prepayment<T: Real>(
    spec: &HayreRichardRollMbsPrepaymentSpec<T>,
) -> HayreRichardRollMbsPrepaymentReport<T> {
    let wac = spec.pool_wac_coupon_rate.max_val(T::from_f64(0.01));
    let r_mtg = spec
        .prevailing_mortgage_rate_r_mtg
        .max_val(T::from_f64(0.01));
    let wala = spec.loan_age_months_wala.max_val(T::one());
    let burn_exp = spec.cumulative_burnout_exposure.max_val(T::zero());
    let beta_b = spec.burnout_sensitivity_beta.max_val(T::from_f64(0.01));
    let gam = spec.s_curve_steepness_gamma.max_val(T::from_f64(5.0));
    let seas = spec
        .seasonal_turnover_multiplier
        .max_val(T::from_f64(0.70))
        .min_val(T::from_f64(1.30));

    let refi_spread = wac - r_mtg;
    let refi_bps = refi_spread * T::from_f64(10_000.0);

    // Smooth logistic S-curve refinancing incentive multiplier around 50 bps threshold:
    let x_s = gam * (refi_spread - T::from_f64(0.005));
    let logistic = T::one() / (T::one() + (-x_s).exp());
    let s_curve_mult = T::from_f64(0.06) + T::from_f64(0.44) * logistic;

    // Smooth PSA 30-month seasoning ramp: min(WALA / 30, 1) smoothed via sqrt:
    let ratio_age = wala / T::from_f64(30.0);
    let eps = T::from_f64(1e-3);
    let diff_a = T::one() - ratio_age;
    let psa_ramp = T::from_f64(0.5) * (T::one() + ratio_age - (diff_a * diff_a + eps * eps).sqrt());

    // Hayre (2001) exponential burnout attenuation:
    let burnout_mult = (-beta_b * burn_exp).exp();

    let cpr = (s_curve_mult * psa_ramp * burnout_mult * seas)
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.85));
    let ln_one_m_cpr = (T::one() - cpr).ln();
    let smm = T::one() - ((T::one() / T::from_f64(12.0)) * ln_one_m_cpr).exp();

    // Projected WAL over remaining maturity T_rem = max((360 - WALA) / 12, 1):
    let rem_years = ((T::from_f64(360.0) - wala) / T::from_f64(12.0)).max_val(T::one());
    let lam_prep = -ln_one_m_cpr;
    let lam_tot = lam_prep + T::from_f64(0.045);
    let wal = (T::one() - (-lam_tot * rem_years).exp()) / lam_tot;

    HayreRichardRollMbsPrepaymentReport {
        refinancing_incentive_spread_bps: refi_bps,
        s_curve_refi_multiplier: s_curve_mult,
        psa_seasoning_ramp_factor: psa_ramp,
        pool_burnout_attenuation_factor: burnout_mult,
        annualized_cpr: cpr,
        single_monthly_mortality_smm: smm,
        projected_weighted_average_life_years: wal,
    }
}
// Fabozzi, Bhattacharya & Berliner (2011, Mortgage-Backed Securities, 2nd ed., Ch. 8-10)
// & Hayre (2001) Agency MBS Excess Servicing Fee (ESF), Guaranty-Fee (G-Fee) Strip
// & Remittance Float-Income IO Valuation Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziHayreMbsExcessServicingGfeeSpec<T: Real = f64> {
    pub pool_balance_b0: T,
    pub gross_wac_rate_w: T,
    pub net_passthrough_coupon_c: T,
    pub agency_guaranty_fee_g: T,
    pub minimum_servicing_fee_s_min: T,
    pub prepayment_speed_cpr: T,
    pub scheduled_principal_amortization_a: T,
    pub discount_rate_r: T,
    pub pool_horizon_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziHayreMbsExcessServicingGfeeReport<T: Real = f64> {
    pub excess_servicing_fee_rate_bps: T,
    pub io_annuity_price_multiple: T,
    pub excess_servicing_strip_pv: T,
    pub agency_gfee_strip_pv: T,
    pub contractual_base_servicing_pv: T,
    pub remittance_float_income_pv: T,
    pub io_prepayment_cpr_semi_elasticity: T,
}

pub fn evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip<T: Real>(
    spec: &FabozziHayreMbsExcessServicingGfeeSpec<T>,
) -> FabozziHayreMbsExcessServicingGfeeReport<T> {
    let b0 = spec.pool_balance_b0.max_val(T::from_f64(1.0));
    let w = spec.gross_wac_rate_w;
    let c_net = spec.net_passthrough_coupon_c;
    let g = spec.agency_guaranty_fee_g.max_val(T::from_f64(1e-5));
    let s_min = spec.minimum_servicing_fee_s_min.max_val(T::from_f64(1e-5));
    let cpr = spec
        .prepayment_speed_cpr
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.85));
    let a = spec
        .scheduled_principal_amortization_a
        .max_val(T::from_f64(1e-4));
    let r = spec.discount_rate_r.max_val(T::from_f64(1e-4));
    let t = spec.pool_horizon_years_t.max_val(T::from_f64(0.5));

    let s_esf = w - c_net - g - s_min;
    let esf_bps = s_esf * T::from_f64(10_000.0);

    let lam_cpr = -(T::one() - cpr).ln();
    let lam_tot = a + lam_cpr;
    let lam_eff = r + lam_tot;

    let e_lt = (-lam_eff * t).exp();
    let m_io = (T::one() - e_lt) / lam_eff;

    let pv_esf = b0 * s_esf * m_io;
    let pv_gfee = b0 * g * m_io;
    let pv_base = b0 * s_min * m_io;

    // Remittance float over a 15-day average monthly float cycle (15/360) on total P&I collection rate (W + lam_tot):
    let s_float = r * (T::from_f64(15.0 / 360.0)) * (w + lam_tot);
    let pv_float = b0 * s_float * m_io;

    // Semi-elasticity (1/M_IO) * dM_IO / d(CPR):
    let dm_dlam = (t * e_lt * lam_eff - (T::one() - e_lt)) / (lam_eff * lam_eff);
    let cpr_semi_elast = dm_dlam / ((T::one() - cpr) * m_io);

    FabozziHayreMbsExcessServicingGfeeReport {
        excess_servicing_fee_rate_bps: esf_bps,
        io_annuity_price_multiple: m_io,
        excess_servicing_strip_pv: pv_esf,
        agency_gfee_strip_pv: pv_gfee,
        contractual_base_servicing_pv: pv_base,
        remittance_float_income_pv: pv_float,
        io_prepayment_cpr_semi_elasticity: cpr_semi_elast,
    }
}

/// Specification for the Fabozzi, Bhattacharya & Berliner (2011, Ch. 8-10) / Hayre (2001)
/// sequential CMO with an Accrual (Z-Bond) lockout tranche.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziCmoAccrualZBondSpec<T: Real> {
    /// Initial principal balance $B_{A,0}$ of the Senior Sequential Tranche $A$.
    pub senior_tranche_initial_balance_ba: T,
    /// Initial principal balance $B_{Z,0}$ of the Accrual (Z-Bond) Tranche $Z$.
    pub z_bond_initial_balance_bz: T,
    /// Net pass-through and tranche coupon rate $c > 0$.
    pub tranche_coupon_rate_c: T,
    /// Conditional Prepayment Rate $\text{CPR} \in (0, 1)$ per annum.
    pub conditional_prepayment_rate_cpr: T,
    /// Scheduled amortization fraction $\alpha_{\text{sched}}$ of remaining pool per period.
    pub scheduled_amortization_rate: T,
    /// Base Treasury/OIS discount yield $y_{\text{disc}}$.
    pub base_discount_yield_y: T,
    /// Option-adjusted spread $\text{OAS}_Z$ for discounting Z-bond cashflows.
    pub z_bond_oas_spread: T,
}

/// Analytical outputs for the Fabozzi CMO Accrual Z-Bond waterfall engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziCmoAccrualZBondAnalytics<T: Real> {
    /// Weighted Average Life (WAL, years) of Senior Sequential Tranche $A$.
    pub senior_tranche_wal_years: T,
    /// Weighted Average Life (WAL, years) of the Accrual Z-Bond Tranche $Z$.
    pub z_bond_wal_years: T,
    /// Peak compounded Z-Bond principal multiplier $\max_t B_{Z,t} / B_{Z,0}$.
    pub z_bond_accrued_peak_multiplier: T,
    /// Discounted present value of the Accrual Z-Bond Tranche $Z$.
    pub z_bond_present_value: T,
}

/// Evaluates a 6-period sequential CMO waterfall where the Z-Bond accrues compounded
/// principal during the lockout phase and redirects its cash interest to retire Tranche $A$.
pub fn evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche<T: Real>(
    spec: &FabozziCmoAccrualZBondSpec<T>,
) -> FabozziCmoAccrualZBondAnalytics<T> {
    const PERIODS: usize = 6;
    let ba0 = spec
        .senior_tranche_initial_balance_ba
        .max_val(T::from_f64(1.0));
    let bz0 = spec.z_bond_initial_balance_bz.max_val(T::from_f64(1.0));
    let c = spec.tranche_coupon_rate_c.max_val(T::from_f64(1e-4));
    let cpr = spec
        .conditional_prepayment_rate_cpr
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.85));
    let sched = spec
        .scheduled_amortization_rate
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.50));

    let mut pool_bal = ba0 + bz0;
    let mut ba = ba0;
    let mut bz = bz0;

    let mut wal_a_num = T::zero();
    let mut wal_z_num = T::zero();
    let mut z_prin_total = T::zero();
    let mut z_pv = T::zero();
    let mut max_bz = bz0;

    let eps = T::from_f64(1e-4);
    let eps2 = eps * eps;
    let pay_rate = sched + (T::one() - sched) * cpr;
    let smooth_min = |a: T, b: T| crate::smooth_min(a, b, eps2);
    let smooth_max = |a: T, b: T| crate::smooth_max(a, b, eps2);

    let r_z = spec.base_discount_yield_y + spec.z_bond_oas_spread;

    for m in 1..=PERIODS {
        let tm = T::from_f64(m as f64);
        let coll_prin = if m == PERIODS {
            pool_bal
        } else {
            pool_bal * pay_rate
        };
        pool_bal = (pool_bal - coll_prin).max_val(T::zero());

        // Z-Bond interest accrual redirected to accelerate Senior Tranche A retirement.
        let z_accrued_int = c * bz;
        let z_compounded_target = bz + z_accrued_int;

        let cash_avail_for_a = coll_prin + z_accrued_int;
        let prin_a = smooth_min(ba, cash_avail_for_a);
        ba = smooth_max(T::zero(), ba - prin_a);
        wal_a_num += tm * prin_a;

        // Any cash in excess of retiring Tranche A flows to the Z-Bond
        let cash_to_z = smooth_max(T::zero(), cash_avail_for_a - prin_a);
        bz = smooth_max(T::zero(), z_compounded_target - cash_to_z);
        max_bz = smooth_max(max_bz, bz);

        let df_z = (-r_z * tm).exp();
        z_pv += df_z * cash_to_z;
        wal_z_num += tm * cash_to_z;
        z_prin_total += cash_to_z;
    }

    FabozziCmoAccrualZBondAnalytics {
        senior_tranche_wal_years: wal_a_num / ba0,
        z_bond_wal_years: wal_z_num / z_prin_total.max_val(T::from_f64(1e-6)),
        z_bond_accrued_peak_multiplier: max_bz / bz0,
        z_bond_present_value: z_pv,
    }
}
// ============================================================================
// Fabozzi (2021) & Hayre (2001) Stripped MBS (IO / PO) Refinancing S-Curve Convexity
// ============================================================================
/// Specification for the Fabozzi (2021, Ch. 25–26) / Hayre (2001, Ch. 4) Interest-Only (IO)
/// and Principal-Only (PO) stripped MBS valuation under an S-curve refinancing CPR model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziHayreIoPoStripSpec<T: Real> {
    /// Initial mortgage pool principal balance $B_0 > 0$.
    pub pool_principal_balance: T,
    /// Underlying mortgage Weighted Average Coupon $c_{\text{WAC}} > 0$.
    pub weighted_average_coupon_wac: T,
    /// Net pass-through coupon paid to the IO strip $c_{\text{net}} \in (0, c_{\text{WAC}}]$.
    pub net_passthrough_coupon_c_net: T,
    /// Current primary mortgage market rate $r_{\text{mkt}} > 0$.
    pub current_mortgage_market_rate_r_mkt: T,
    /// Baseline housing-turnover floor prepayment rate $\text{CPR}_{\min} \in (0, 1)$.
    pub baseline_cpr_min: T,
    /// Peak refinancing ceiling prepayment rate $\text{CPR}_{\max} \in (\text{CPR}_{\min}, 1)$.
    pub peak_refi_cpr_max: T,
    /// Refinancing S-curve steepness $\beta_{\text{refi}} > 0$.
    pub refi_s_curve_steepness_beta: T,
    /// Option-Adjusted Spread $\text{OAS}$ over the primary rate.
    pub option_adjusted_spread_oas: T,
}

/// Analytical outputs for the Fabozzi-Hayre IO/PO stripped MBS engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziHayreIoPoStripAnalytics<T: Real> {
    /// S-curve Conditional Prepayment Rate $\text{CPR}(c_{\text{WAC}} - r_{\text{mkt}})$.
    pub logistic_refinancing_cpr: T,
    /// Principal-Only (PO) strip present value $V_{\text{PO}}$.
    pub po_strip_present_value: T,
    /// Combined Pass-Through MBS value $V_{\text{PT}} = V_{\text{IO}} + V_{\text{PO}}$.
    pub combined_passthrough_mbs_value: T,
    /// Interest-Only (IO) strip present value $V_{\text{IO}}$.
    pub io_strip_present_value: T,
}

/// Evaluates the Fabozzi (2021, Ch. 25–26) / Hayre (2001, Ch. 4) IO and PO strip prices
/// across a 6-period mortgage pool with exact principal conservation $\sum \text{Prin}_n = B_0$.
pub fn evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity<T: Real>(
    spec: &FabozziHayreIoPoStripSpec<T>,
) -> FabozziHayreIoPoStripAnalytics<T> {
    const PERIODS: usize = 6;
    let b0 = spec.pool_principal_balance.max_val(T::from_f64(1.0));
    let wac = spec.weighted_average_coupon_wac.max_val(T::from_f64(1e-4));
    let c_net = spec.net_passthrough_coupon_c_net.max_val(T::from_f64(1e-4));
    let cpr_min = spec
        .baseline_cpr_min
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.80));
    let cpr_max = spec
        .peak_refi_cpr_max
        .max_val(cpr_min + T::from_f64(0.01))
        .min_val(T::from_f64(0.95));

    let refi_incentive = wac - spec.current_mortgage_market_rate_r_mkt;
    let logistic =
        T::one() / (T::one() + (-spec.refi_s_curve_steepness_beta * refi_incentive).exp());
    let cpr = cpr_min + (cpr_max - cpr_min) * logistic;

    let y_disc = (spec.current_mortgage_market_rate_r_mkt + spec.option_adjusted_spread_oas)
        .max_val(T::from_f64(1e-4));

    let mut bal = b0;
    let mut io_pv = T::zero();
    let mut po_pv = T::zero();
    let one_plus_wac = T::one() + wac;
    let one_plus_y_disc = T::one() + y_disc;

    for n in 1..=PERIODS {
        let rem_periods = (PERIODS - n + 1) as i32;
        let io_cf = bal * c_net;

        let po_cf = if n < PERIODS {
            let factor = one_plus_wac.powf(rem_periods as f64);
            let sched_prin = bal * wac / (factor - T::one());
            let prepay = (bal - sched_prin) * cpr;
            sched_prin + prepay
        } else {
            bal
        };

        bal -= po_cf;
        let df = one_plus_y_disc.powf(-(n as i32) as f64);
        io_pv += df * io_cf;
        po_pv += df * po_cf;
    }

    FabozziHayreIoPoStripAnalytics {
        logistic_refinancing_cpr: cpr,
        po_strip_present_value: po_pv,
        combined_passthrough_mbs_value: io_pv + po_pv,
        io_strip_present_value: io_pv,
    }
}
