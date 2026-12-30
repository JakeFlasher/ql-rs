use super::FixedIncomeError;
use crate::convertible_bond::annuity as continuous_annuity;
use ql_ad::Real;
use ql_curves::{YieldTermStructure, ZeroSpreadedCurve};
use ql_math::ou_moments::{decay_ratio, exponential_b, log_ratio};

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

pub(crate) fn scheduled_fraction<T: Real>(wac: T) -> impl Fn(usize) -> T {
    amortization_fraction(wac / 12.)
}

// Scheduled principal as a fraction of the performing balance is
// r / ((1 + r)^n - 1). Factor out the growth for positive rates to
// avoid overflow and retain the smooth zero-rate limit.
fn amortization_fraction<T: Real>(r: T) -> impl Fn(usize) -> T {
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

pub(crate) fn logistic_sigmoid<T: Real>(z: T) -> T {
    if z.val() < 0. {
        let e = z.exp();
        e / (T::one() + e)
    } else {
        T::one() / (T::one() + (-z).exp())
    }
}

pub(crate) fn monthly_mortality<T: Real>(annual: T) -> T {
    if annual.val() == 1. {
        return T::one();
    }
    -((-annual).ln_1p() / 12.).exp_m1()
}

// Prepayments apply only to the balance left after scheduled amortization.
pub(crate) fn monthly_principal<T: Real>(balance: T, fraction: T, smm: T) -> (T, T) {
    let due = balance * fraction;
    let remaining = balance - due;
    if smm.val() == 1. {
        return (balance, remaining);
    }
    let prepaid = remaining * smm;
    (due + prepaid, prepaid)
}

pub(crate) fn seasoning_ramp(age: usize, month: usize) -> f64 {
    (age.saturating_add(month) as f64 / 30.).min(1.)
}

// The caller converts PSA points to a multiple of the standard ramp.
pub(crate) fn psa_principal_schedule<T: Real>(
    fractions: &[T],
    mut balance: T,
    multiplier: T,
    age: usize,
) -> Vec<T> {
    let plateau = multiplier * 0.06;
    fractions
        .iter()
        .enumerate()
        .map(|(i, &fraction)| {
            let cpr = (plateau * seasoning_ramp(age, i + 1))
                .max_val(T::zero())
                .min_val(T::one());
            let (paid, _) = monthly_principal(balance, fraction, monthly_mortality(cpr));
            balance = (balance - paid).max_val(T::zero());
            paid
        })
        .collect()
}

pub(crate) fn per_unit<T: Real>(amount: T, units: T) -> T {
    if units.val() == 0. {
        T::zero()
    } else {
        amount / units
    }
}

// Allow rounding the quoted face and summing the nonnegative class balances.
pub(crate) fn cmo_face_matches(pool: f64, sum: f64, classes: usize) -> bool {
    (pool - sum).abs() <= f64::EPSILON * (classes as f64 + 1.) * pool.abs()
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

/// Deterministic IO/PO strip illustration with seasoning, a fixed seasonal
/// pattern starting in month one, refinancing incentive and burnout. See
/// [Fuster, Lucca & Vickery, §4.2](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr1001.pdf#page=15)
/// for the economic channels. The seasonal coefficients are illustrative.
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
    /// Parallel bump of the mortgage and nominal annual discount rates.
    /// Positive quotes are in basis points. Nonpositive quotes default to 1 bp.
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
pub fn analyze_davidson_levin_mbs_io_po_strips<T: Real>(
    s: &DavidsonLevinIoPoStripMbsSpec<T>,
) -> DavidsonLevinIoPoStripMbsReport<T> {
    use crate::mbs_cmo_stochastic::bump::{Bump, Scenario};
    let n = s.remaining_months.max(1);
    let scheduled = scheduled_fraction(s.wac_annual);
    let h = if s.rate_bump_bps.val() > 0. {
        s.rate_bump_bps * 1e-4
    } else {
        T::from_f64(1e-4)
    };
    let zero = T::zero();
    let one = Bump::flat(T::one());
    let coupon = s.pass_through_coupon_annual / 12.;
    let yield_m = Bump::new(s.discount_rate_annual / 12., h / 12., zero);
    let discount = one.quotient(one + yield_m);
    let incentive = s.wac_annual - s.current_mortgage_rate - s.refi_threshold_spread;
    let refi = Bump::new(incentive, -h, zero)
        .scale(s.refi_slope)
        .logistic()
        .scale(s.max_refi_cpr);
    let exponent = s.burnout_exponent.max_val(zero);
    let seasons = [
        0.94, 0.92, 0.96, 1.0, 1.05, 1.10, 1.12, 1.10, 1.04, 0.98, 0.91, 0.88,
    ];
    let mut contractual = s.notional;
    let mut survival = one;
    let mut df = one;
    let mut exposure = Bump::flat(zero);
    let mut life = zero;
    let mut initial_cpr = zero;
    for m in 1..=n {
        df = df * discount;
        let opening = survival.scale(contractual);
        exposure += opening * df;
        life += opening.center();
        let weight = if m == 1 {
            one
        } else {
            survival.burnout(exponent)
        };
        let cpr = ((Bump::flat(s.turnover_base_cpr) + refi * weight)
            * seasoning_ramp(s.loan_age_months, m)
            * seasons[(m - 1) % 12])
            .positive()
            .minimum(one);
        if m == 1 {
            initial_cpr = cpr.center();
        }
        contractual -= contractual * scheduled(n - m + 1);
        survival = survival * (one - cpr.mortality());
    }
    // Principal equals the decline in balance. Summing by parts gives
    // PO = face - monthly yield * discounted opening balances. The same
    // balances price the IO and give WAL without principal differencing.
    let face = Bump::flat(s.notional);
    let io = exposure.scale(coupon);
    let po = face - exposure * yield_m;
    let pt = face + exposure * (Bump::flat(coupon) - yield_m);
    let duration = |p: Bump<T>| -per_unit(p.odd, p.center()) / h;
    let convexity = |p: Bump<T>| per_unit(p.even, p.center()) * 2. / (h * h);
    DavidsonLevinIoPoStripMbsReport {
        io_strip_price: io.center(),
        po_strip_price: po.center(),
        pass_through_price: pt.center(),
        strip_replication_error: io.center() + po.center() - pt.center(),
        io_effective_duration: duration(io),
        po_effective_duration: duration(po),
        pass_through_effective_duration: duration(pt),
        io_effective_convexity: convexity(io),
        po_effective_convexity: convexity(po),
        initial_cpr,
        weighted_average_life_years: per_unit(life, s.notional) / 12.,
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
    mbs_oas(&schedule, market_price)
}

fn mbs_oas<T: Real>(schedule: &[(f64, T)], target: T) -> Result<T, FixedIncomeError> {
    use FixedIncomeError::{InvalidInput, SolverFailed};
    if schedule
        .iter()
        .any(|(_, w)| !w.all_lanes_finite() || w.val() < 0.)
        || !schedule.iter().any(|(_, w)| w.val() > 0.)
    {
        return Err(InvalidInput);
    }
    crate::mbs_cmo_path_oas::fit_timed_spread(
        schedule.iter().copied(),
        T::one(),
        T::zero(),
        T::zero(),
        target,
    )
    .ok_or(SolverFailed)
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
    let cdr = spec.cdr.max_val(T::zero()).min_val(T::one());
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
            + cpr_span * logistic_sigmoid(spec.refi_slope * (inc - spec.refi_inflection));
        cpr *= T::from_f64(seasoning_ramp(spec.seasoning_months, m));
        cpr = cpr.max_val(T::zero()).min_val(T::one());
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
    /// NaN when the pool pays off and no back-month price can be inferred.
    pub breakeven_drop: T,
    pub implied_repo_rate: T,
    pub net_roll_advantage: T,
    pub surviving_factor: T,
}
pub fn analyze_tba_dollar_roll<T: Real>(s: &TbaDollarRollSpec<T>) -> TbaDollarRollReport<T> {
    let a_sched = scheduled_fraction(s.wac)(s.remaining_months.max(1));
    let smm = monthly_mortality(s.assumed_cpr.max_val(T::zero()).min_val(T::one()));
    let surv = (T::one() - a_sched) * (T::one() - smm);
    let monthly_coupon = s.pass_through_rate / 12.0 * 100.0;
    let dirty = s.front_clean_price + monthly_coupon * s.front_accrued_fraction;
    let drop = s.front_clean_price - s.back_clean_price;
    // Collect principal at par. Only the surviving face buys at the back price.
    let net_coupon = monthly_coupon
        * (T::from_f64(1. - s.front_accrued_fraction) + surv * s.back_accrued_fraction);
    let carry = |price: T| net_coupon + (T::one() - surv) * (T::from_f64(100.) - price);
    let earnings = carry(s.back_clean_price) - drop;
    let financed = dirty * s.roll_period_years;
    let cost = financed * s.repo_rate;
    TbaDollarRollReport {
        price_drop: drop,
        breakeven_drop: if surv.val() > 0. {
            (carry(s.front_clean_price) - cost) / surv
        } else {
            T::from_f64(f64::NAN)
        },
        implied_repo_rate: if financed.val() > 0. {
            earnings / financed
        } else {
            T::from_f64(f64::NAN)
        },
        net_roll_advantage: cost - earnings,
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
    /// Refinancing multiplier after the final monthly observation.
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
        let response =
            logistic_sigmoid(spec.refi_slope * (incentive - spec.refi_incentive_threshold));
        let refi_cpr = burnout_factor * spec.max_refi_cpr * response;
        let psa_ramp = seasoning_ramp(spec.seasoning_months, m);
        let cpr = ((spec.turnover_cpr + refi_cpr) * psa_ramp)
            .max_val(T::zero())
            .min_val(T::one());
        let smm = monthly_mortality(cpr);

        let interest_pass = bal * pass_rate_m;
        let (total_prin, _) = monthly_principal(bal, scheduled(n - m + 1), smm);
        let cf = interest_pass + total_prin;
        schedule.push((t, cf * df_base));
        prin_time += total_prin * t;
        prin_total += total_prin;
        bal = (bal - total_prin).max_val(T::zero());

        cum_burnout += ql_ad::smooth_positive_part(incentive, 1e-4).0 / 12.;
        burnout_factor = (-spec.burnout_beta * cum_burnout).exp();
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
        let oas = mbs_oas(&pool.discounted_cashflows, spec.market_price)?;
        let model_price_zero_oas = pool
            .discounted_cashflows
            .iter()
            .fold(T::zero(), |pv, &(_, w)| pv + w);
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
    let k = s.mean_reversion_kappa.max_val(T::zero());
    let dt = (s.maturity_time_t2 - s.fixing_time_t1).max_val(T::zero());
    let t = s.fixing_time_t1;
    let loading = decay_ratio(k * dt);
    let b12 = dt * loading;
    let b01 = t * decay_ratio(k * t);
    let bracket = b01 * b01 + b12 * t * decay_ratio(k * t * 2.);
    let bias = s.short_rate_vol * s.short_rate_vol * 0.5 * loading * bracket;
    let age = s.pool_age_months.max_val(T::zero());
    let ramp = s.psa_ramp_months.max_val(T::from_f64(1e-10));
    let u = age / ramp;
    let eps2 = T::from_f64(1e-8);
    let psa = crate::smooth_max(T::zero(), crate::smooth_min(u, T::one(), eps2), eps2);
    let incentive = s.wac_coupon - s.current_mortgage_rate;
    let logistic =
        logistic_sigmoid(s.refi_steepness_gamma * (incentive - s.refi_incentive_threshold));
    let cpr = psa
        * (s.min_cpr_turnover + (s.max_cpr_refi - s.min_cpr_turnover) * logistic)
            .max_val(T::zero())
            .min_val(T::from_f64(0.999999));
    let smm = monthly_mortality(cpr);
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
            let eff_hazard = (s.current_mortgage_rate + cpr).max_val(T::zero());
            rem_years * decay_ratio(eff_hazard * rem_years)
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
    let sim_pool_prin = |speed: T| {
        let multiplier = if speed.val() > 10. {
            speed * 0.01
        } else {
            speed
        };
        psa_principal_schedule(&fractions, s.original_balance, multiplier, 0)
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
    let face = tr_bal.iter().map(|b| b.val()).sum();
    let funded = cmo_face_matches(s.original_balance.val(), face, k_tr);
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
    let mut pac_due = T::zero();
    for m in 1..=n_m {
        let t = m as f64 / 12.0;
        let df = curve.discount_factor(t) * (-oas * t).exp();
        let p_tot = pool_prin[m - 1];
        let pool_int = pool_bal * pass_m;
        pool_pv += (p_tot + pool_int) * df;
        pool_wal_num += p_tot * t;
        let mut tr_int_sum = T::zero();
        let mut strip = T::zero();
        for i in 0..k_tr {
            let coupon = s.tranches[i].coupon_rate;
            let icf = tr_bal[i] * coupon / 12.0;
            tr_int_raw[i] = icf;
            tr_int_sum += icf;
            if funded {
                strip += tr_bal[i] * ((s.pass_through_rate - coupon) / 12.);
            }
        }
        // The value-only API also accepts partial structures. Include
        // the interest on unmatched face in their residual.
        if !funded {
            strip = pool_int - tr_int_sum;
        }
        let int_scale = if strip.val() < 0. && tr_int_sum.val() > 0. {
            pool_int / tr_int_sum
        } else {
            T::one()
        };
        for (tranche, &interest) in tranches.iter_mut().zip(&tr_int_raw) {
            let icf = interest * int_scale;
            tranche.total_interest += icf;
            tranche.pv += icf * df;
        }
        io_pv += strip.max_val(T::zero()) * df;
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
            pac_due += schedule[m - 1];
            for (i, tranche) in s.tranches.iter().enumerate() {
                if tranche.is_pac {
                    let alloc = pay(i, rem_p.min_val(pac_due));
                    rem_p = (rem_p - alloc).max_val(T::zero());
                    pac_due = (pac_due - alloc).max_val(T::zero());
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

/// Monthly PSA speeds are quoted in points (100 denotes standard PSA).
pub fn evaluate_davidson_levin_cmo_pac_companion_waterfall<T: Real>(
    s: &DavidsonLevinCmoPacCompanionSpec<T>,
) -> DavidsonLevinCmoPacCompanionReport<T> {
    monthly_pac_waterfall(s, &[]).0
}

// Size the classes once per unit of pool par. Stress scenarios use the same
// plan and waterfall as the priced path, without discounting their cashflows.
fn monthly_pac_waterfall<T: Real>(
    s: &DavidsonLevinCmoPacCompanionSpec<T>,
    stress_psa: &[f64],
) -> (DavidsonLevinCmoPacCompanionReport<T>, [T; 2]) {
    let months = s.num_periods.max(1);
    let fractions: Vec<_> = (1..=months)
        .rev()
        .map(scheduled_fraction(s.gross_wac_rate))
        .collect();
    let principal = |psa: T| psa_principal_schedule(&fractions, T::one(), psa / 100., 0);
    let low = principal(s.pac_lower_psa);
    let high = principal(s.pac_upper_psa);
    let mut support_par = T::zero();
    let plan: Vec<_> = low
        .iter()
        .zip(&high)
        .map(|(&a, &b)| {
            let target = a.min_val(b);
            support_par += a - target;
            target
        })
        .collect();
    // Form the smaller class directly to avoid subtracting nearly equal pars.
    let pac_par = if support_par.val() > 0.5 {
        let pac = plan.iter().fold(T::zero(), |sum, &p| sum + p);
        support_par = T::one() - pac;
        pac
    } else {
        T::one() - support_par
    };
    let face = s.initial_pool_balance;
    let coupon = s.net_coupon_rate / 12.;
    let mut pac_pv = T::zero();
    let mut support_pv = T::zero();
    let mut deviation = T::zero();
    let mut broken = T::zero();
    let mut total = T::zero();
    let mut project = |payments: &[T], price: bool| {
        // If every installment is covered, all excess sums to companion
        // par. Avoid manufacturing a final PAC shortfall from roundoff.
        let protected = payments.iter().zip(&plan).all(|(a, p)| a.val() >= p.val());
        let mut pac_bal = pac_par;
        let mut support_bal = support_par;
        let mut due = T::zero();
        let mut pac_wal = T::zero();
        let mut support_wal = T::zero();
        for (i, (&available, &target)) in payments.iter().zip(&plan).enumerate() {
            let t = (i + 1) as f64 / 12.;
            let (pac, support, overflow) = if protected {
                (target, available - target, T::zero())
            } else {
                // Catch up missed PAC installments before paying the companion.
                due += target;
                let scheduled = available.min_val(due).min_val(pac_bal);
                let excess = (available - scheduled).max_val(T::zero());
                let support = excess.min_val(support_bal);
                let overflow = excess - support;
                let pac = scheduled + overflow;
                due = (due - pac).max_val(T::zero());
                (pac, support, overflow)
            };
            if price {
                let df = (-s.discount_yield * t).exp();
                pac_pv += (pac + pac_bal * coupon) * df;
                support_pv += (support + support_bal * coupon) * df;
                broken += overflow;
                deviation += (pac - target).abs();
                total += pac + support;
            }
            pac_wal += pac * t;
            support_wal += support * t;
            pac_bal = (pac_bal - pac).max_val(T::zero());
            support_bal = (support_bal - support).max_val(T::zero());
        }
        if face.val() == 0. {
            [T::zero(); 2]
        } else {
            [
                per_unit(pac_wal, pac_par),
                per_unit(support_wal, support_par),
            ]
        }
    };
    let actual = project(&principal(s.realized_psa), true);
    let mut min_wal = actual;
    let mut max_wal = actual;
    if !stress_psa.is_empty() {
        let stresses = stress_psa
            .iter()
            .map(|&speed| principal(T::from_f64(speed)));
        for payments in [low, high].into_iter().chain(stresses) {
            let wal = project(&payments, false);
            for i in 0..2 {
                min_wal[i] = min_wal[i].min_val(wal[i]);
                max_wal[i] = max_wal[i].max_val(wal[i]);
            }
        }
    }
    let report = DavidsonLevinCmoPacCompanionReport {
        pac_initial_par_share: pac_par * face,
        support_initial_par_share: support_par * face,
        pac_present_value: pac_pv * face,
        support_present_value: support_pv * face,
        pac_wal_years: actual[0],
        support_wal_years: actual[1],
        pac_schedule_deviation_l1: deviation * face,
        support_lockout_broken_collar_amount: broken * face,
        principal_waterfall_conservation_error: (T::one() - total).abs() * face,
    };
    (report, std::array::from_fn(|i| max_wal[i] - min_wal[i]))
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

/// Constant-intensity bullet proxy per 100 face. Dollar-roll carry uses a
/// single month of prepayments without a separate amortization schedule.
pub fn evaluate_tuckman_specified_pool_payup_and_dollar_roll<T: Real>(
    s: &TuckmanSpecifiedPoolDollarRollSpec<T>,
) -> TuckmanSpecifiedPoolDollarRollReport<T> {
    let cpr = s.ctd_tba_cpr.max_val(T::zero()).min_val(T::one());
    let specified = (cpr * s.llb_pool_cpr_multiplier)
        .max_val(T::zero())
        .min_val(T::one());
    let t = s.effective_maturity_years;
    let premium = (s.net_coupon_rate - s.discount_yield) * 100.;
    let annuity = |p: T| {
        if p.val() == 1. {
            T::zero()
        } else {
            continuous_annuity(s.discount_yield - (-p).ln_1p(), t)
        }
    };
    let generic_ann = annuity(cpr);
    let specified_ann = annuity(specified);
    // Difference the annuities analytically for nearly identical CPRs.
    let ann_diff = if (cpr - specified).val().abs() < 0.1 * (1. - cpr.val()) {
        let spread = ((cpr - specified) / (T::one() - cpr)).ln_1p();
        let base = s.discount_yield - (-specified).ln_1p();
        spread * t * t * exponential_b(base * t, spread * t, 1.)
    } else {
        specified_ann - generic_ann
    };
    let tba = T::from_f64(100.) + premium * generic_ann;
    let sp = T::from_f64(100.) + premium * specified_ann;
    let pay = premium * ann_diff;
    let drop = s.tba_front_month_price - s.tba_back_month_price;
    let smm = monthly_mortality(cpr);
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
    /// Ratio of companion and PAC WAL ranges over 0, 100, 200, 300, 500 PSA,
    /// both collar endpoints and the realized speed. A flat PAC range gives
    /// positive infinity if companion WAL varies and NaN if both ranges vanish.
    pub companion_wal_variability_over_pac: T,
    pub principal_waterfall_conservation_error: T,
}

/// Six-year monthly waterfall. PSA speeds are quoted in points (100 is
/// standard PSA), yields are continuously compounded and WAL is in years.
pub fn evaluate_fabozzi_pac_companion_cmo_waterfall<T: Real>(
    spec: &FabozziPacCompanionCmoSpec<T>,
) -> FabozziPacCompanionCmoReport<T> {
    let (r, [pac_range, support_range]) = monthly_pac_waterfall(
        &DavidsonLevinCmoPacCompanionSpec {
            initial_pool_balance: spec.initial_pool_balance,
            gross_wac_rate: spec.wac_coupon,
            net_coupon_rate: spec.tranche_coupon,
            num_periods: 72,
            pac_lower_psa: spec.psa_lower_band,
            pac_upper_psa: spec.psa_upper_band,
            realized_psa: spec.realized_psa_speed,
            discount_yield: spec.discount_yield,
        },
        &[0., 100., 200., 300., 500.],
    );
    let variability = if pac_range.val() == 0. {
        T::from_f64(if support_range.val() > 0. {
            f64::INFINITY
        } else {
            f64::NAN
        })
    } else {
        support_range / pac_range
    };
    FabozziPacCompanionCmoReport {
        pac_initial_principal: r.pac_initial_par_share,
        companion_initial_principal: r.support_initial_par_share,
        pac_tranche_pv: r.pac_present_value,
        companion_tranche_pv: r.support_present_value,
        pac_weighted_average_life: r.pac_wal_years,
        companion_weighted_average_life: r.support_wal_years,
        companion_wal_variability_over_pac: variability,
        principal_waterfall_conservation_error: r.principal_waterfall_conservation_error,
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

// Discounted opening balances and principal per unit of face for six
// annual installments. Borrower WAC determines the amortization schedule.
fn annual_mortgage_strips<T: Real>(wac: T, yield_rate: T, cpr: T) -> (T, T) {
    let scheduled = amortization_fraction(wac);
    let log_rate = yield_rate.ln_1p();
    let mut balance = T::one();
    let mut annuity = T::zero();
    let mut po = T::zero();
    for year in 1..=6 {
        let df = (-log_rate * year as f64).exp();
        let due = balance * scheduled(7 - year);
        let principal = due + (balance - due) * cpr;
        annuity += balance * df;
        po += principal * df;
        balance -= principal;
    }
    (annuity, po)
}

/// Six annual payments with constant projected CPR capped at 85%.
pub fn evaluate_fabozzi_specified_pool_io_po_payup<T: Real>(
    spec: &FabozziSpecifiedPoolIoPoSpec<T>,
) -> FabozziSpecifiedPoolIoPoReport<T> {
    let incentive = spec.wac_coupon - spec.current_mortgage_rate - 0.005;
    let logistic = logistic_sigmoid(spec.s_curve_steepness_kappa * incentive);
    let base = spec.base_turnover_cpr.max_val(T::zero());
    let refi_wave = (spec.max_refi_cpr - base).max_val(T::zero()) * logistic;
    let damp = spec
        .spec_pool_burnout_dampener
        .max_val(T::zero())
        .min_val(T::one());
    let tba_cpr = (base + refi_wave).min_val(T::from_f64(0.85));
    let spec_cpr = (base + damp * refi_wave).min_val(T::from_f64(0.85));
    let (ann_spec, po) = annual_mortgage_strips(spec.wac_coupon, spec.discount_yield, spec_cpr);
    let (ann_tba, _) = annual_mortgage_strips(spec.wac_coupon, spec.discount_yield, tba_cpr);
    // A par coupon equal to the discount yield values the pool exactly at par.
    let premium = spec.pass_through_coupon - spec.discount_yield;
    let pt_spec = T::one() + premium * ann_spec;
    let pt_tba = T::one() + premium * ann_tba;
    let io = spec.pass_through_coupon * ann_spec;
    let face = spec.par_notional;
    FabozziSpecifiedPoolIoPoReport {
        generic_tba_cpr: tba_cpr,
        specified_pool_cpr: spec_cpr,
        io_strip_pv: io * face,
        po_strip_pv: po * face,
        pass_through_pv: pt_spec * face,
        generic_tba_pv: pt_tba * face,
        specified_pool_payup_32nds: (ann_spec - ann_tba) * premium * 3200.,
        io_po_additivity_error: (pt_spec - (io + po)).abs() * face,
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

/// Ten-year servicing proxy. Effective runoff combines the annual CPR
/// with 2.2% scheduled amortization on the surviving pool. A recaptured
/// refinancing retains servicing. Background turnover remains a termination.
pub fn evaluate_fabozzi_agency_msr_valuation<T: Real>(
    spec: &FabozziAgencyMsrValuationSpec<T>,
) -> FabozziAgencyMsrValuationReport<T> {
    let net = spec.gross_servicing_fee_rate + spec.ancillary_float_income_rate
        - spec.annual_servicing_cost_rate;
    let base = spec.base_turnover_cpr.max_val(T::zero()).min_val(T::one());
    let peak = spec.max_refi_cpr.max_val(base).min_val(T::one());
    let kappa = spec.refi_scurve_steepness_kappa.max_val(T::zero());
    let alpha = spec
        .lender_recapture_fraction_alpha
        .max_val(T::zero())
        .min_val(T::one());
    let horizon = T::from_f64(10.);
    let refinancing = |rate: T| {
        let incentive = spec.wac_mortgage_coupon - rate - 0.005;
        (peak - base) * logistic_sigmoid(kappa * incentive)
    };
    let runoff = |refi: T, recaptured: T| {
        spec.ois_discount_plus_oas_rate
            + base
            + (T::one() - recaptured) * refi
            + (T::one() - base - refi) * 0.022
    };
    let rate = spec.current_primary_mortgage_rate;
    let refi = refinancing(rate);
    let effective = runoff(refi, alpha);
    let multiple = continuous_annuity(effective, horizon);
    let unmitigated = continuous_annuity(runoff(refi, T::zero()), horizon);
    let retained = alpha * refi;
    let uplift = retained * exponential_b(effective, retained, 10.);
    // The signed fee cancels from relative rate sensitivity, including
    // the continuous limit as the fee approaches zero.
    let bumped = |dr: f64| continuous_annuity(runoff(refinancing(rate + dr), alpha), horizon);
    let duration = (bumped(-0.0025) - bumped(0.0025)) / (multiple * 0.005);
    FabozziAgencyMsrValuationReport {
        net_servicing_strip_bps: net * 10_000.,
        scurve_conditional_prepayment_rate: base + refi,
        unmitigated_msr_fair_value_pct: net * unmitigated * 100.,
        recapture_adjusted_msr_fair_value_pct: net * multiple * 100.,
        msr_servicing_multiple_x: multiple,
        effective_mortgage_rate_duration: duration,
        recapture_value_uplift_bps: net * uplift * 10_000.,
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

/// Thirty-year seasoning proxy with an 85% CPR cap and a separate
/// 4.5% scheduled amortization intensity in the WAL estimate.
pub fn evaluate_hayre_richard_roll_mbs_prepayment<T: Real>(
    spec: &HayreRichardRollMbsPrepaymentSpec<T>,
) -> HayreRichardRollMbsPrepaymentReport<T> {
    let wac = spec.pool_wac_coupon_rate;
    let r_mtg = spec.prevailing_mortgage_rate_r_mtg;
    let wala = spec.loan_age_months_wala.max_val(T::zero());
    let burn_exp = spec.cumulative_burnout_exposure.max_val(T::zero());
    let beta_b = spec.burnout_sensitivity_beta.max_val(T::zero());
    let gam = spec.s_curve_steepness_gamma.max_val(T::zero());
    let seas = spec.seasonal_turnover_multiplier.max_val(T::zero());

    let refi_spread = wac - r_mtg;
    let refi_bps = refi_spread * T::from_f64(10_000.0);

    // Smooth logistic S-curve refinancing incentive multiplier around 50 bps threshold:
    let x_s = gam * (refi_spread - T::from_f64(0.005));
    let logistic = logistic_sigmoid(x_s);
    let s_curve_mult = T::from_f64(0.06) + T::from_f64(0.44) * logistic;

    // Smooth PSA 30-month seasoning ramp: min(WALA / 30, 1) smoothed via sqrt:
    let ratio_age = wala.max_val(T::one()) / 30.;
    let eps = T::from_f64(1e-3);
    let diff_a = T::one() - ratio_age;
    let psa_ramp = T::from_f64(0.5) * (T::one() + ratio_age - (diff_a * diff_a + eps * eps).sqrt());

    // Hayre (2001) exponential burnout attenuation:
    let burnout_mult = (-beta_b * burn_exp).exp();

    let cpr = (s_curve_mult * psa_ramp * burnout_mult * seas)
        .max_val(T::zero())
        .min_val(T::from_f64(0.85));
    let smm = monthly_mortality(cpr);
    let rem_years = (T::from_f64(360.) - wala).max_val(T::zero()) / 12.;
    let wal = continuous_annuity(T::from_f64(0.045) - (-cpr).ln_1p(), rem_years);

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

/// Continuous-runoff servicing strip with an 85% CPR cap. The scheduled
/// amortization input is an annual intensity and the float lag is 15/360.
pub fn evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip<T: Real>(
    spec: &FabozziHayreMbsExcessServicingGfeeSpec<T>,
) -> FabozziHayreMbsExcessServicingGfeeReport<T> {
    let b0 = spec.pool_balance_b0.max_val(T::zero());
    let w = spec.gross_wac_rate_w;
    let c_net = spec.net_passthrough_coupon_c;
    let g = spec.agency_guaranty_fee_g.max_val(T::zero());
    let s_min = spec.minimum_servicing_fee_s_min.max_val(T::zero());
    let cpr = spec
        .prepayment_speed_cpr
        .max_val(T::zero())
        .min_val(T::from_f64(0.85));
    let a = spec.scheduled_principal_amortization_a.max_val(T::zero());
    let r = spec.discount_rate_r;
    let t = spec.pool_horizon_years_t.max_val(T::zero());
    let s_esf = w - c_net - g - s_min;
    let esf_bps = s_esf * 10_000.;
    let lam_tot = a - (-cpr).ln_1p();
    let x = (r + lam_tot) * t;
    let annuity = decay_ratio(x);
    let m_io = t * annuity;
    let pv_esf = b0 * s_esf * m_io;
    let pv_gfee = b0 * g * m_io;
    let pv_base = b0 * s_min * m_io;

    // Remittance float over a 15-day average monthly float cycle (15/360) on total P&I collection rate (W + lam_tot):
    let s_float = r * (T::from_f64(15.0 / 360.0)) * (w + lam_tot);
    let pv_float = b0 * s_float * m_io;

    // The log-annuity derivative is minus the weighted mean payment time.
    let first_moment = exponential_b(x, T::zero(), 1.);
    let cpr_semi_elast = -(first_moment / annuity) * t / (T::one() - cpr);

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
    /// Positive principal payments only, per SIFMA Standard Formulas H.1.
    pub z_bond_wal_years: T,
    /// Peak compounded Z-Bond principal multiplier $\max_t B_{Z,t} / B_{Z,0}$.
    pub z_bond_accrued_peak_multiplier: T,
    /// Discounted present value of the Accrual Z-Bond Tranche $Z$.
    pub z_bond_present_value: T,
}

/// Six annual payments with full accrual. Each Z coupon is capitalized
/// before allocating principal to A, then to Z, including after A retires.
pub fn evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche<T: Real>(
    spec: &FabozziCmoAccrualZBondSpec<T>,
) -> FabozziCmoAccrualZBondAnalytics<T> {
    let ba0 = spec.senior_tranche_initial_balance_ba.max_val(T::zero());
    let bz0 = spec.z_bond_initial_balance_bz.max_val(T::zero());
    // Keep the balance sum and the time-weighted payouts in units of face.
    let unit = ba0.val().max(bz0.val()).max(f64::MIN_POSITIVE);
    let (ba0, bz0) = (ba0 / unit, bz0 / unit);
    let c = spec.tranche_coupon_rate_c.max_val(T::zero());
    let cpr = spec
        .conditional_prepayment_rate_cpr
        .max_val(T::zero())
        .min_val(T::one());
    let sched = spec
        .scheduled_amortization_rate
        .max_val(T::zero())
        .min_val(T::one());
    let pay_rate = sched + (T::one() - sched) * cpr;
    let r_z = spec.base_discount_yield_y + spec.z_bond_oas_spread;
    let mut ba = ba0;
    let mut bz = bz0;
    let mut wal_a = T::zero();
    let mut wal_z = T::zero();
    let mut z_paid = T::zero();
    let mut z_pv = T::zero();
    let mut peak = bz0;
    for year in 1..=6 {
        let t = year as f64;
        let full = year == 6 || pay_rate.val() == 1.;
        let principal = (ba + bz) * pay_rate;
        // After the senior class retires, pay-through of the current
        // coupon is interest. Only a net reduction of Z counts for WAL.
        let principal_z = if full {
            bz
        } else {
            (principal - ba).max_val(T::zero())
        };
        let accrual = c * bz;
        bz += accrual;
        peak = peak.max_val(bz);
        let (pay_a, pay_z) = if full {
            (ba, bz)
        } else {
            let available = principal + accrual;
            let pay_a = available.min_val(ba);
            (pay_a, (available - pay_a).min_val(bz))
        };
        ba -= pay_a;
        bz -= pay_z;
        wal_a += per_unit(pay_a, ba0) * t;
        wal_z += principal_z * t;
        z_paid += principal_z;
        z_pv += (-r_z * t).exp() * pay_z;
    }
    FabozziCmoAccrualZBondAnalytics {
        senior_tranche_wal_years: wal_a,
        z_bond_wal_years: per_unit(wal_z, z_paid),
        z_bond_accrued_peak_multiplier: per_unit(peak, bz0),
        z_bond_present_value: z_pv * unit,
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
    let face = spec.pool_principal_balance.max_val(T::zero());
    let wac = spec.weighted_average_coupon_wac.max_val(T::zero());
    let base = spec.baseline_cpr_min.max_val(T::zero()).min_val(T::one());
    let peak = spec.peak_refi_cpr_max.max_val(base).min_val(T::one());
    let incentive = wac - spec.current_mortgage_market_rate_r_mkt;
    let cpr = base + (peak - base) * logistic_sigmoid(spec.refi_s_curve_steepness_beta * incentive);
    let y = spec.current_mortgage_market_rate_r_mkt + spec.option_adjusted_spread_oas;
    let y = if y.val() <= -1. { T::from_f64(1e-4) } else { y };
    let (annuity, po) = annual_mortgage_strips(wac, y, cpr);
    let io = spec.net_passthrough_coupon_c_net.max_val(T::zero()) * annuity;
    FabozziHayreIoPoStripAnalytics {
        logistic_refinancing_cpr: cpr,
        po_strip_present_value: po * face,
        combined_passthrough_mbs_value: (io + po) * face,
        io_strip_present_value: io * face,
    }
}
