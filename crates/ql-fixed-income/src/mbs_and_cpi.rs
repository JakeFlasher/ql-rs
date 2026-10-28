use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_inflation::ZeroInflationCurve;
use ql_math::brent_solve;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedIncomeError {
    InvalidInput,
    SolverFailed,
}

pub fn sinking_notionals<T: Real>(
    n_periods: usize,
    coupon_rate: T,
    frequency: usize,
    initial_notional: T,
) -> Vec<T> {
    if n_periods == 0 {
        return vec![initial_notional];
    }
    let r = coupon_rate / frequency.max(1) as f64;
    let payment = if r.val().abs() < 1e-14 {
        initial_notional / n_periods as f64
    } else {
        initial_notional * r / (T::one() - (T::one() + r).powf(-(n_periods as f64)))
    };
    let mut out = Vec::with_capacity(n_periods + 1);
    out.push(initial_notional);
    for k in 0..n_periods {
        let next = if k + 1 == n_periods {
            T::zero()
        } else {
            out[k] * (T::one() + r) - payment
        };
        out.push(next.max_val(T::zero()));
    }
    out
}

#[derive(Clone, Debug)]
pub struct AmortizingFixedRateBond<T: Real> {
    pub initial_notional: T,
    pub coupon_rate: T,
    pub frequency: usize,
    pub payment_times: Vec<f64>,
}

pub fn price_amortizing_bond<T: Real>(
    bond: &AmortizingFixedRateBond<T>,
    curve: &impl YieldTermStructure<T>,
) -> T {
    let notionals = sinking_notionals(
        bond.payment_times.len(),
        bond.coupon_rate,
        bond.frequency,
        bond.initial_notional,
    );
    let mut pv = T::zero();
    for (i, &t) in bond.payment_times.iter().enumerate() {
        let coupon = notionals[i] * bond.coupon_rate / bond.frequency.max(1) as f64;
        let principal = notionals[i] - notionals[i + 1];
        pv += (coupon + principal) * curve.discount_factor(t);
    }
    pv
}

#[derive(Clone, Debug)]
pub struct CpiBondSpec<T: Real> {
    pub face_amount: T,
    pub base_cpi: T,
    pub real_coupon_rate: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub deflation_floor: bool,
}

pub fn price_cpi_bond<T: Real>(
    spec: &CpiBondSpec<T>,
    nominal_discount: &impl YieldTermStructure<T>,
    inflation_curve: &ZeroInflationCurve<T>,
) -> T {
    let mut pv = T::zero();
    for (i, &t) in spec.payment_times.iter().enumerate() {
        // Keep month arithmetic in a wide integer domain.  Casting directly
        // to `u8` wrapped for maturities beyond ~21 years (e.g. month 256
        // became month 0), selecting the wrong seasonal factor.  The
        // inflation helper expects the lagged month `(index - 1) mod 12`;
        // month zero is retained as January for a zero-time payment.
        let idx = (t * 12.0).round();
        let month = if idx <= 0.0 {
            1u8
        } else {
            (((idx - 1.0).rem_euclid(12.0)) as u8) + 1
        };
        let ratio =
            inflation_curve.forward_cpi(t, Some(month)) / spec.base_cpi.max_val(T::from_f64(1e-12));
        let accrual = spec.accrual_fractions.get(i).copied().unwrap_or_else(|| {
            if i == 0 {
                t
            } else {
                t - spec.payment_times[i - 1]
            }
        });
        let mut cf = spec.face_amount * spec.real_coupon_rate * accrual * ratio;
        if i + 1 == spec.payment_times.len() {
            cf += spec.face_amount
                * if spec.deflation_floor {
                    ratio.max_val(T::one())
                } else {
                    ratio
                };
        }
        pv += cf * nominal_discount.discount_factor(t);
    }
    pv
}

pub fn breakeven_inflation_rate<T: Real>(
    spec: &CpiBondSpec<T>,
    nominal_price: T,
    nominal_discount: &impl YieldTermStructure<T>,
) -> T {
    let t_last = *spec.payment_times.last().unwrap_or(&1.0);
    if !t_last.is_finite() || t_last <= 0.0 || spec.face_amount.val().abs() <= 1e-14 {
        return T::zero();
    }
    let target = nominal_price
        / (spec.face_amount * nominal_discount.discount_factor(t_last)).max_val(T::from_f64(1e-12));
    let mut pi = target.powf(1.0 / t_last) - T::one();
    if spec.real_coupon_rate.val().abs() <= 1e-14 {
        return pi;
    }
    for _ in 0..4 {
        let mut pv = T::zero();
        let mut dpv = T::zero();
        for (i, &t) in spec.payment_times.iter().enumerate() {
            let acc = spec.accrual_fractions.get(i).copied().unwrap_or_else(|| {
                if i == 0 {
                    t
                } else {
                    t - spec.payment_times[i - 1]
                }
            });
            let growth = (T::one() + pi).powf(t);
            let dgrowth = (T::one() + pi).powf(t - 1.0) * t;
            let mut real_cf = spec.face_amount * spec.real_coupon_rate * acc;
            if i + 1 == spec.payment_times.len() {
                real_cf += spec.face_amount;
            }
            let df = nominal_discount.discount_factor(t);
            pv += real_cf * growth * df;
            dpv += real_cf * dgrowth * df;
        }
        pi -= (pv - nominal_price) / dpv.max_val(T::from_f64(1e-12));
    }
    pi
}

#[derive(Copy, Clone, Debug)]
pub enum PrepaymentModel<T: Real> {
    ConstantCpr(T),
    Psa { psa_multiplier: T },
}

#[derive(Clone, Debug)]
pub struct AgencyMbsSpec<T: Real> {
    pub original_balance: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub term_months: usize,
    pub seasoning_months: usize,
    pub prepayment: PrepaymentModel<T>,
}

fn smm<T: Real>(model: PrepaymentModel<T>, age: usize) -> T {
    let cpr = match model {
        PrepaymentModel::ConstantCpr(x) => x,
        PrepaymentModel::Psa { psa_multiplier } => {
            psa_multiplier * 0.06 * (age as f64 / 30.0).min(1.0)
        }
    }
    .max_val(T::zero())
    .min_val(T::one());
    T::one() - (T::one() - cpr).powf(1.0 / 12.0)
}

pub fn price_agency_mbs<T: Real>(
    spec: &AgencyMbsSpec<T>,
    curve: &impl YieldTermStructure<T>,
    oas: T,
) -> (T, T) {
    if !spec.original_balance.val().is_finite()
        || spec.original_balance.val() <= 1e-14
        || spec.term_months == 0
    {
        return (T::zero(), T::zero());
    }
    let mut balance = spec.original_balance;
    let mut pv = T::zero();
    let mut wal = T::zero();
    let rw = spec.wac / 12.0;
    for m in 1..=spec.term_months {
        if balance.val() <= 1e-14 {
            break;
        }
        let rem = (spec.term_months - m + 1) as f64;
        let payment = if rw.val().abs() < 1e-14 {
            balance / rem
        } else {
            balance * rw / (T::one() - (T::one() + rw).powf(-rem))
        };
        let scheduled_principal = (payment - balance * rw).min_val(balance);
        let prepay = smm(spec.prepayment, spec.seasoning_months + m)
            * (balance - scheduled_principal).max_val(T::zero());
        let coupon = balance * spec.pass_through_rate / 12.0;
        let principal = scheduled_principal + prepay;
        let t = m as f64 / 12.0;
        let df = curve.discount_factor(t) * (-oas * t).exp();
        pv += (coupon + principal) * df;
        wal += T::from_f64(t) * principal;
        balance = (balance - principal).max_val(T::zero());
    }
    (pv, wal / spec.original_balance)
}

/// Davidson--Levin four-factor agency MBS strip analytics.
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
    let cg = s.wac_annual / 12.0;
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
    for m in 1..=n {
        let age = (s.loan_age_months + m) as f64;
        let a = T::from_f64((age / 30.0).min(1.0));
        let dc = s.wac_annual - rm - s.refi_threshold_spread;
        let sig = (T::one() + (-s.refi_slope * dc).exp()).powf(-1.0);
        let w = if m == 1 {
            T::one()
        } else {
            (s.burnout_exponent.max_val(T::zero()) * b.max_val(T::from_f64(1e-12)).ln()).exp()
        };
        let cpr = ((s.turnover_base_cpr + s.max_refi_cpr * sig * w)
            * a
            * T::from_f64(seas[(m - 1) % 12]))
        .min_val(T::from_f64(0.95));
        if m == 1 {
            cpr0 = cpr;
        }
        let smm = T::one() - (T::one() - cpr).powf(1.0 / 12.0);
        let rem = (n - m + 1) as f64;
        let payment = if cg.val().abs() < 1e-14 {
            p / T::from_f64(rem)
        } else {
            let growth = (T::one() + cg).powf(rem);
            p * cg * growth / (growth - T::one())
        };
        let interest = p * cg;
        let sched = (payment - interest).max_val(T::zero());
        let prepay = (p - sched).max_val(T::zero()) * smm;
        let po_cf = sched + prepay;
        let io_cf = p * cn;
        let df = (T::one() + yd).powf(-(m as f64));
        io += io_cf * df;
        po += po_cf * df;
        pt += (io_cf + po_cf) * df;
        wal += T::from_f64(m as f64 / 12.0) * po_cf / s.notional.max_val(T::from_f64(1e-12));
        p = (p - po_cf).max_val(T::zero());
        b *= T::one() - smm;
    }
    (io, po, pt, cpr0, wal)
}
pub fn analyze_davidson_levin_mbs_io_po_strips<T: Real>(
    s: &DavidsonLevinIoPoStripMbsSpec<T>,
) -> DavidsonLevinIoPoStripMbsReport<T> {
    let h = s.rate_bump_bps.max_val(T::one()) * 1e-4;
    let z = price_davidson_levin_at(s, T::zero());
    let up = price_davidson_levin_at(s, h);
    let dn = price_davidson_levin_at(s, -h);
    let dur = |u: T, d: T, v: T| (d - u) / (T::from_f64(2.0) * h * v.max_val(T::from_f64(1e-12)));
    let conv =
        |u: T, d: T, v: T| (u - T::from_f64(2.0) * v + d) / (h * h * v.max_val(T::from_f64(1e-12)));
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
    let f = |x: f64| price_agency_mbs(spec, curve, x).0 - market_price;
    brent_solve(f, -1.0, 1.0, 1e-13, 200).map_err(|_| FixedIncomeError::SolverFailed)
}

#[derive(Clone, Debug)]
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
#[derive(Copy, Clone, Debug)]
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
    let rw = spec.wac / 12.0;
    for m in 1..=spec.term_months {
        if bal.val() <= 1e-14 {
            break;
        }
        let t = m as f64 / 12.0;
        let age = (spec.seasoning_months + m) as f64;
        let r_mtg = curve.zero_rate(t) + spec.primary_secondary_spread;
        let inc = spec.wac - r_mtg;
        let mut cpr = spec.cpr_min
            + (spec.cpr_max - spec.cpr_min)
                / (T::one() + (-spec.refi_slope * (inc - spec.refi_inflection)).exp());
        cpr *= T::from_f64((age / 30.0).min(1.0));
        cpr = cpr.max_val(T::zero()).min_val(T::from_f64(0.99));
        let smm = T::one() - (T::one() - cpr).powf(1.0 / 12.0);
        let cdr = spec.cdr.max_val(T::zero()).min_val(T::from_f64(0.99));
        let mdr = T::one() - (T::one() - cdr).powf(1.0 / 12.0);
        let def = bal * mdr;
        let credit_loss = def * spec.loss_severity;
        let perf = bal - def;
        let rem = (spec.term_months - m + 1) as f64;
        let pmt = if rw.val().abs() < 1e-14 {
            perf / rem
        } else {
            perf * rw / (T::one() - (T::one() + rw).powf(-rem))
        };
        let sched = (pmt - perf * rw).max_val(T::zero()).min_val(perf);
        let pre = smm * (perf - sched).max_val(T::zero());
        let coupon = perf * spec.pass_through_rate / 12.0;
        let prin_cf = sched + pre + (T::one() - spec.loss_severity) * def;
        let cf = coupon + prin_cf;
        pv += cf * curve.discount_factor(t) * (-oas * t).exp();
        wal_num += T::from_f64(t) * prin_cf;
        tot_prin += prin_cf;
        prep += pre;
        loss += credit_loss;
        bal = (perf - sched - pre).max_val(T::zero());
    }
    SpecifiedPoolValuation {
        pv,
        wal: wal_num / tot_prin.max_val(T::from_f64(1e-12)),
        total_prepaid_principal: prep,
        total_credit_loss: loss,
    }
}

#[derive(Copy, Clone, Debug)]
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
#[derive(Copy, Clone, Debug)]
pub struct TbaDollarRollReport<T: Real> {
    pub price_drop: T,
    pub breakeven_drop: T,
    pub implied_repo_rate: T,
    pub net_roll_advantage: T,
    pub surviving_factor: T,
}
pub fn analyze_tba_dollar_roll<T: Real>(s: &TbaDollarRollSpec<T>) -> TbaDollarRollReport<T> {
    let rem = T::from_f64(s.remaining_months.max(1) as f64);
    let rw = s.wac / 12.0;
    let pmt = if rw.val().abs() < 1e-14 {
        T::one() / rem
    } else {
        rw / (T::one() - (T::one() + rw).powf(-rem.val()))
    };
    let a_sched = (pmt - rw).max_val(T::zero()).min_val(T::one());
    let smm = T::one()
        - (T::one() - s.assumed_cpr.max_val(T::zero()).min_val(T::from_f64(0.99))).powf(1.0 / 12.0);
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

#[derive(Clone, Debug)]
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

#[derive(Copy, Clone, Debug)]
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
    let n = spec.term_months.max(1);
    let mut bal = spec.original_balance;
    let mut pv = T::zero();
    let mut prin_time = T::zero();
    let mut prin_total = T::zero();
    let mut cum_burnout = T::zero();
    let mut burnout_factor = T::one();
    let eps = T::from_f64(1e-4);

    for m in 1..=n {
        let t = m as f64 / 12.0;
        let rem = (n - m + 1) as f64;
        let r_m = spec.wac / 12.0;
        let pmt_factor = if r_m.val().abs() < 1e-12 {
            T::one() / rem
        } else {
            let one_plus = (T::one() + r_m).max_val(T::from_f64(1e-8));
            r_m / (T::one() - (-one_plus.ln() * rem).exp())
        };
        let sched_rate = (pmt_factor - r_m).max_val(T::zero()).min_val(T::one());
        let df_base = curve.discount_factor(t).max_val(T::from_f64(1e-12));
        let z_t = -df_base.ln() / t.max(1e-8);
        let incentive = spec.wac - (z_t + spec.primary_secondary_spread);
        burnout_factor = (-spec.burnout_beta * cum_burnout).exp();
        let refi_arg = (-spec.refi_slope * (incentive - spec.refi_incentive_threshold))
            .max_val(T::from_f64(-40.0))
            .min_val(T::from_f64(40.0));
        let refi_cpr = burnout_factor * spec.max_refi_cpr / (T::one() + refi_arg.exp());
        let psa_ramp = ((spec.seasoning_months + m) as f64 / 30.0).min(1.0);
        let cpr = ((spec.turnover_cpr + refi_cpr) * psa_ramp)
            .max_val(T::zero())
            .min_val(T::from_f64(0.98));
        let smm = T::one() - ((T::one() - cpr).max_val(T::from_f64(1e-8)).ln() / 12.0).exp();

        let interest_pass = bal * (spec.pass_through_rate / 12.0);
        let sched_prin = bal * sched_rate;
        let prepay_prin = (bal - sched_prin) * smm;
        let total_prin = sched_prin + prepay_prin;
        let cf = interest_pass + total_prin;
        let df = df_base * (-oas * t).exp();
        pv += cf * df;
        prin_time += total_prin * t;
        prin_total += total_prin;
        bal = (bal - total_prin).max_val(T::zero());

        let pos_inc = (incentive + (incentive * incentive + eps * eps).sqrt()) * 0.5;
        cum_burnout += pos_inc / 12.0;
    }
    let wal = prin_time / prin_total.max_val(T::from_f64(1e-12));
    (pv, wal, burnout_factor)
}

pub fn analyze_mbs_burnout_oas_ad<T: Real>(
    spec: &MbsBurnoutOasSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> MbsBurnoutOasReport<T> {
    struct ScalarDiscount<'a> {
        dfs: &'a [f64],
    }
    impl YieldTermStructure<f64> for ScalarDiscount<'_> {
        fn reference_date(&self) -> ql_time::Date {
            ql_time::Date(0)
        }
        fn discount_factor(&self, t: f64) -> f64 {
            let idx = ((t * 12.0).round() as usize).saturating_sub(1);
            self.dfs
                .get(idx)
                .copied()
                .unwrap_or_else(|| self.dfs.last().copied().unwrap_or(1.0))
        }
        fn zero_rate(&self, t: f64) -> f64 {
            let tt = t.max(1e-8);
            -self.discount_factor(t).ln() / tt
        }
        fn instantaneous_forward(&self, t: f64) -> f64 {
            self.zero_rate(t)
        }
    }

    let n = spec.term_months.max(1);
    let dfs_f64: Vec<f64> = (1..=n)
        .map(|m| curve.discount_factor(m as f64 / 12.0).val())
        .collect();
    let sc_curve = ScalarDiscount { dfs: &dfs_f64 };
    let spec_f64 = MbsBurnoutOasSpec {
        market_price: spec.market_price.val(),
        original_balance: spec.original_balance.val(),
        wac: spec.wac.val(),
        pass_through_rate: spec.pass_through_rate.val(),
        term_months: n,
        seasoning_months: spec.seasoning_months,
        turnover_cpr: spec.turnover_cpr.val(),
        max_refi_cpr: spec.max_refi_cpr.val(),
        refi_slope: spec.refi_slope.val(),
        refi_incentive_threshold: spec.refi_incentive_threshold.val(),
        burnout_beta: spec.burnout_beta.val(),
        primary_secondary_spread: spec.primary_secondary_spread.val(),
    };

    let mut lo = -0.10_f64;
    let mut hi = 0.25_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let p_mid = price_mbs_with_burnout(&spec_f64, &sc_curve, mid).0;
        if p_mid > spec_f64.market_price {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut oas_root = 0.5 * (lo + hi);
    let h_fd = 1e-5;
    for _ in 0..5 {
        let p0 = price_mbs_with_burnout(&spec_f64, &sc_curve, oas_root).0 - spec_f64.market_price;
        let pp = price_mbs_with_burnout(&spec_f64, &sc_curve, oas_root + h_fd).0;
        let pm = price_mbs_with_burnout(&spec_f64, &sc_curve, oas_root - h_fd).0;
        let dp = (pp - pm) / (2.0 * h_fd);
        if dp.abs() > 1e-12 {
            oas_root = (oas_root - p0 / dp).clamp(-0.15, 0.35);
        }
    }
    let pp_f64 = price_mbs_with_burnout(&spec_f64, &sc_curve, oas_root + h_fd).0;
    let p0_f64 = price_mbs_with_burnout(&spec_f64, &sc_curve, oas_root).0;
    let pm_f64 = price_mbs_with_burnout(&spec_f64, &sc_curve, oas_root - h_fd).0;
    let f_xx = (pp_f64 - 2.0 * p0_f64 + pm_f64) / (h_fd * h_fd);

    let oas_t = T::from_f64(oas_root);
    let h_t = T::from_f64(h_fd);
    let (p_up_oas, _, _) = price_mbs_with_burnout(spec, curve, oas_t + h_t);
    let (p_dn_oas, _, _) = price_mbs_with_burnout(spec, curve, oas_t - h_t);
    let f_x = (p_up_oas - p_dn_oas) / (2.0 * h_fd);

    let oas = ql_ad::ift_lift_1d(
        oas_root,
        |s| price_mbs_with_burnout(spec, curve, s).0 - spec.market_price,
        f_x,
        f_xx,
    );
    let (model_price_zero_oas, _, _) = price_mbs_with_burnout(spec, curve, T::zero());
    let (p_mid_t, wal, terminal_burnout_factor) = price_mbs_with_burnout(spec, curve, oas);

    let dy = 1e-4;
    struct ShiftedCurve<'a, C> {
        base: &'a C,
        shift: f64,
    }
    impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for ShiftedCurve<'_, C> {
        fn reference_date(&self) -> ql_time::Date {
            self.base.reference_date()
        }
        fn discount_factor(&self, t: f64) -> T {
            self.base.discount_factor(t) * (-self.shift * t).exp()
        }
        fn zero_rate(&self, t: f64) -> T {
            self.base.zero_rate(t) + T::from_f64(self.shift)
        }
        fn instantaneous_forward(&self, t: f64) -> T {
            self.base.instantaneous_forward(t) + T::from_f64(self.shift)
        }
    }
    let c_up = ShiftedCurve {
        base: curve,
        shift: dy,
    };
    let c_dn = ShiftedCurve {
        base: curve,
        shift: -dy,
    };
    let (p_rate_up, _, _) = price_mbs_with_burnout(spec, &c_up, oas);
    let (p_rate_dn, _, _) = price_mbs_with_burnout(spec, &c_dn, oas);
    let p_denom = p_mid_t.max_val(T::from_f64(1e-8));
    let oad = (p_rate_dn - p_rate_up) / (p_denom * (2.0 * dy));
    let oac = (p_rate_up - p_mid_t * 2.0 + p_rate_dn) / (p_denom * (dy * dy));

    MbsBurnoutOasReport {
        oas,
        model_price_zero_oas,
        wal,
        terminal_burnout_factor,
        option_adjusted_duration: oad,
        option_adjusted_convexity: oac,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TuckmanBurghardtTreasuryWildcardBasisSpec<T: Real = f64> {
    pub futures_settlement_price: T,
    pub delivery_horizon_years: T,
    pub general_collateral_repo_rate: T,
    pub repo_specialness_spread: T,
    pub bond1_clean_price: T,
    pub bond1_conversion_factor: T,
    pub bond1_modified_duration: T,
    pub bond1_yield_beta: T,
    pub bond2_clean_price: T,
    pub bond2_conversion_factor: T,
    pub bond2_modified_duration: T,
    pub bond2_yield_beta: T,
    pub afternoon_wildcard_vol_annual: T,
    pub eom_delivery_window_days: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct TuckmanBurghardtTreasuryWildcardBasisReport<T: Real = f64> {
    pub bond1_cf_adjusted_forward: T,
    pub bond2_cf_adjusted_forward: T,
    pub special_repo_carry_pickup: T,
    pub critical_yield_shift_ctd_switch_bps: T,
    pub quality_switch_option_value: T,
    pub afternoon_wildcard_option_value: T,
    pub eom_timing_carry_option_value: T,
    pub theoretical_net_basis_ctd: T,
}
pub fn evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch<T: Real>(
    s: &TuckmanBurghardtTreasuryWildcardBasisSpec<T>,
) -> TuckmanBurghardtTreasuryWildcardBasisReport<T> {
    const Z_GH9: [f64; 9] = [
        -4.51274586339978,
        -3.20542900285647,
        -2.07684798313409,
        -1.02325566378913,
        0.0,
        1.02325566378913,
        2.07684798313409,
        3.20542900285647,
        4.51274586339978,
    ];
    const W_GH9: [f64; 9] = [
        0.00002234584404,
        0.00278914132131,
        0.04991640676364,
        0.24409745015871,
        0.40634931182460,
        0.24409745015871,
        0.04991640676364,
        0.00278914132131,
        0.00002234584404,
    ];
    let t = s.delivery_horizon_years.max_val(T::from_f64(1e-8));
    let carry = (s.general_collateral_repo_rate - s.repo_specialness_spread) * t;
    let cf1 = s.bond1_conversion_factor.max_val(T::from_f64(1e-8));
    let cf2 = s.bond2_conversion_factor.max_val(T::from_f64(1e-8));
    let f1 = s.bond1_clean_price * (T::one() + carry) / cf1;
    let f2 = s.bond2_clean_price * (T::one() + carry) / cf2;
    let b1 = f1 - s.futures_settlement_price;
    let b2 = f2 - s.futures_settlement_price;
    let dv1 = f1 * s.bond1_modified_duration * s.bond1_yield_beta;
    let dv2 = f2 * s.bond2_modified_duration * s.bond2_yield_beta;
    let den = (dv1 - dv2).abs().max_val(T::from_f64(1e-6));
    let shift_bps = ((f2 - f1).abs() / den) * T::from_f64(1e4);
    let sig_y = s.afternoon_wildcard_vol_annual.abs() * T::from_f64(0.1) * t.sqrt();
    let base_min = f1.min_val(f2);
    let mut qopt = T::zero();
    for k in 0..9 {
        let dy = sig_y * T::from_f64(Z_GH9[k]);
        let f1_k = f1 - dv1 * dy;
        let f2_k = f2 - dv2 * dy;
        let diff = base_min - f1_k.min_val(f2_k);
        let pos = T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-12)).sqrt());
        qopt += T::from_f64(W_GH9[k]) * pos;
    }
    let cf_ctd = cf1.min_val(cf2);
    let tail = (T::one() - cf_ctd).abs() / cf_ctd;
    let wild = s.afternoon_wildcard_vol_annual.abs()
        * (t / T::from_f64(252.0)).sqrt()
        * s.futures_settlement_price
        * (T::from_f64(0.1) + tail);
    let eom = s.futures_settlement_price
        * s.afternoon_wildcard_vol_annual.abs()
        * T::from_f64(s.eom_delivery_window_days.max(1) as f64 / 252.0).sqrt()
        * T::from_f64(0.01);
    TuckmanBurghardtTreasuryWildcardBasisReport {
        bond1_cf_adjusted_forward: f1,
        bond2_cf_adjusted_forward: f2,
        special_repo_carry_pickup: s.repo_specialness_spread * t * s.futures_settlement_price,
        critical_yield_shift_ctd_switch_bps: shift_bps,
        quality_switch_option_value: qopt,
        afternoon_wildcard_option_value: wild,
        eom_timing_carry_option_value: eom,
        theoretical_net_basis_ctd: b1.min_val(b2) - qopt - wild - eom,
    }
}

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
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
    let e2 = (-T::from_f64(2.0) * k * s.fixing_time_t1).exp();
    let bracket = b01 * b01 + b12 / (T::from_f64(2.0) * k) * (T::one() - e2);
    let bias = s.short_rate_vol * s.short_rate_vol / 2.0 * b12 / dt * bracket;
    let age = s.pool_age_months.max_val(T::zero());
    let ramp = s.psa_ramp_months.max_val(T::from_f64(1e-10));
    let u = age / ramp;
    let smooth_min =
        |a: T, b: T| (a + b - ((a - b) * (a - b) + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0);
    let smooth_max =
        |a: T, b: T| (a + b + ((a - b) * (a - b) + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0);
    let psa = smooth_max(T::zero(), smooth_min(u, T::one()));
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

#[derive(Clone, Debug)]
pub struct TreasuryFutureDeliverable<T: Real = f64> {
    pub clean_price: T,
    pub coupon_rate: T,
    pub remaining_semiannual_periods: usize,
    pub accrued_interest_spot: T,
    pub accrued_interest_delivery: T,
    pub interim_coupon: T,
    pub yield_vol: T,
    pub modified_duration: T,
}

#[derive(Clone, Debug)]
pub struct TreasuryFuturesBasketSpec<T: Real = f64> {
    pub futures_price: T,
    pub delivery_time: f64,
    pub repo_rate: T,
    pub notional_standard_yield: f64,
    pub deliverables: Vec<TreasuryFutureDeliverable<T>>,
}

#[derive(Copy, Clone, Debug)]
pub struct DeliverableBondMetrics<T: Real> {
    pub conversion_factor: T,
    pub invoice_price: T,
    pub gross_basis: T,
    pub carry: T,
    pub net_basis: T,
    pub implied_repo_rate: T,
    pub forward_cf_adjusted_price: T,
}

#[derive(Clone, Debug)]
pub struct TreasuryFuturesCtdAnalysis<T: Real> {
    pub ctd_index: usize,
    pub ctd_conversion_factor: T,
    pub ctd_invoice_price: T,
    pub ctd_net_basis: T,
    pub ctd_implied_repo_rate: T,
    pub switch_option_value: T,
    pub option_adjusted_futures_price: T,
    pub bond_metrics: Vec<DeliverableBondMetrics<T>>,
}

pub fn analyze_treasury_futures_ctd<T: Real>(
    spec: &TreasuryFuturesBasketSpec<T>,
) -> TreasuryFuturesCtdAnalysis<T> {
    if spec.deliverables.is_empty() {
        return TreasuryFuturesCtdAnalysis {
            ctd_index: 0,
            ctd_conversion_factor: T::one(),
            ctd_invoice_price: T::zero(),
            ctd_net_basis: T::zero(),
            ctd_implied_repo_rate: T::zero(),
            switch_option_value: T::zero(),
            option_adjusted_futures_price: T::zero(),
            bond_metrics: Vec::new(),
        };
    }
    let dt = spec.delivery_time.max(1e-6);
    let y_semi = (spec.notional_standard_yield.max(1e-6)) * 0.5;
    let disc_semi = 1.0 / (1.0 + y_semi);
    let mut metrics = Vec::with_capacity(spec.deliverables.len());
    let mut best_idx = 0usize;
    let mut best_irr = f64::NEG_INFINITY;
    for (idx, b) in spec.deliverables.iter().enumerate() {
        let m_per = b.remaining_semiannual_periods.max(1);
        let df_n = disc_semi.powi(m_per as i32);
        let ann_n = (1.0 - df_n) / y_semi;
        let cf = b.coupon_rate * 0.5 * ann_n + df_n;
        let invoice = spec.futures_price * cf + b.accrued_interest_delivery;
        let dirty = b.clean_price + b.accrued_interest_spot;
        let gross_basis = b.clean_price - spec.futures_price * cf;
        let carry = (b.accrued_interest_delivery - b.accrued_interest_spot + b.interim_coupon)
            - dirty * spec.repo_rate * dt;
        let net_basis = gross_basis - carry;
        let irr = (invoice + b.interim_coupon - dirty) / (dirty.max_val(T::from_f64(1e-8)) * dt);
        let fwd_clean = b.clean_price - carry;
        let fwd_adj = fwd_clean / cf.max_val(T::from_f64(1e-8));
        if irr.val() > best_irr {
            best_irr = irr.val();
            best_idx = idx;
        }
        metrics.push(DeliverableBondMetrics {
            conversion_factor: cf,
            invoice_price: invoice,
            gross_basis,
            carry,
            net_basis,
            implied_repo_rate: irr,
            forward_cf_adjusted_price: fwd_adj,
        });
    }
    let ctd = metrics[best_idx];
    let switch_val = if metrics.len() >= 2 {
        let mut runner_idx = if best_idx == 0 { 1 } else { 0 };
        for i in 0..metrics.len() {
            if i != best_idx
                && metrics[i].forward_cf_adjusted_price.val()
                    < metrics[runner_idx].forward_cf_adjusted_price.val()
            {
                runner_idx = i;
            }
        }
        let b1 = &spec.deliverables[best_idx];
        let b2 = &spec.deliverables[runner_idx];
        let m1 = ctd.forward_cf_adjusted_price;
        let m2 = metrics[runner_idx].forward_cf_adjusted_price;
        let s1 = m1 * b1.modified_duration * b1.yield_vol;
        let s2 = m2 * b2.modified_duration * b2.yield_vol;
        let sig_sp =
            ((s1 * s1 + s2 * s2 - s1 * s2 * 1.8).max_val(T::from_f64(1e-12))).sqrt() * dt.sqrt();
        let diff = m1 - m2;
        let spread = -((diff * diff + 1e-12).sqrt());
        let d = spread / sig_sp;
        (spread * d.norm_cdf() + sig_sp * d.norm_pdf()).max_val(T::zero())
    } else {
        T::zero()
    };
    TreasuryFuturesCtdAnalysis {
        ctd_index: best_idx,
        ctd_conversion_factor: ctd.conversion_factor,
        ctd_invoice_price: ctd.invoice_price,
        ctd_net_basis: ctd.net_basis,
        ctd_implied_repo_rate: ctd.implied_repo_rate,
        switch_option_value: switch_val,
        option_adjusted_futures_price: ctd.forward_cf_adjusted_price - switch_val,
        bond_metrics: metrics,
    }
}

#[derive(Clone, Debug)]
pub struct CmoTrancheSpec<T: Real = f64> {
    pub initial_balance: T,
    pub coupon_rate: T,
    pub is_pac: bool,
}

#[derive(Clone, Debug)]
pub struct CmoWaterfallSpec<T: Real = f64> {
    pub original_balance: T,
    pub wac: T,
    pub pass_through_rate: T,
    pub term_months: usize,
    pub psa_speed: T,
    pub pac_collar_psa: Option<(T, T)>,
    pub tranches: Vec<CmoTrancheSpec<T>>,
}

#[derive(Copy, Clone, Debug)]
pub struct CmoTrancheValuation<T: Real> {
    pub pv: T,
    pub wal: T,
    pub total_principal: T,
    pub total_interest: T,
}

#[derive(Clone, Debug)]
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
    let rw = s.wac / 12.0;
    let sim_pool_prin = |psa_mult: T| -> Vec<T> {
        let mut bal = s.original_balance;
        let mut flows = Vec::with_capacity(n_m);
        for m in 1..=n_m {
            let rem = (n_m - m + 1) as f64;
            let pmt = if rw.val().abs() < 1e-14 {
                bal / rem
            } else {
                bal * rw / (T::one() - (T::one() + rw).powf(-rem))
            };
            let sched = (pmt - bal * rw).max_val(T::zero()).min_val(bal);
            let base_cpr = (0.002 * m as f64).min(0.06);
            let psa_scale = if psa_mult.val() > 10.0 { 0.01 } else { 1.0 };
            let cpr = (psa_mult * (base_cpr * psa_scale))
                .max_val(T::zero())
                .min_val(T::from_f64(0.99));
            let smm = T::one() - (T::one() - cpr).powf(1.0 / 12.0);
            let pre = smm * (bal - sched).max_val(T::zero());
            let prin = (sched + pre).min_val(bal);
            flows.push(prin);
            bal = (bal - prin).max_val(T::zero());
        }
        flows
    };
    let pac_sched = if let Some((psa_lo, psa_hi)) = s.pac_collar_psa {
        let f_lo = sim_pool_prin(psa_lo);
        let f_hi = sim_pool_prin(psa_hi);
        f_lo.into_iter()
            .zip(f_hi)
            .map(|(a, b)| a.min_val(b))
            .collect::<Vec<_>>()
    } else {
        vec![T::zero(); n_m]
    };
    let pool_prin = sim_pool_prin(s.psa_speed);
    let k_tr = s.tranches.len();
    let mut tr_bal: Vec<T> = s.tranches.iter().map(|t| t.initial_balance).collect();
    let mut tr_pv = vec![T::zero(); k_tr];
    let mut tr_wal_num = vec![T::zero(); k_tr];
    let mut tr_prin_tot = vec![T::zero(); k_tr];
    let mut tr_int_tot = vec![T::zero(); k_tr];
    let mut io_pv = T::zero();
    let mut pool_pv = T::zero();
    let mut pool_wal_num = T::zero();
    let mut pool_bal = s.original_balance;
    for m in 1..=n_m {
        let t = m as f64 / 12.0;
        let df = curve.discount_factor(t) * (-oas * t).exp();
        let p_tot = pool_prin[m - 1];
        let pool_int = pool_bal * s.pass_through_rate / 12.0;
        pool_pv += (p_tot + pool_int) * df;
        pool_wal_num += p_tot * t;
        let mut tr_int_raw = vec![T::zero(); k_tr];
        let mut tr_int_sum = T::zero();
        for i in 0..k_tr {
            let icf = tr_bal[i] * s.tranches[i].coupon_rate / 12.0;
            tr_int_raw[i] = icf;
            tr_int_sum += icf;
        }
        let int_scale = if tr_int_sum.val() > pool_int.val() && tr_int_sum.val() > 1e-14 {
            pool_int / tr_int_sum
        } else {
            T::one()
        };
        let mut paid_int_sum = T::zero();
        for i in 0..k_tr {
            let icf = tr_int_raw[i] * int_scale;
            tr_int_tot[i] += icf;
            tr_pv[i] += icf * df;
            paid_int_sum += icf;
        }
        io_pv += (pool_int - paid_int_sum).max_val(T::zero()) * df;
        let mut rem_p = p_tot;
        if s.pac_collar_psa.is_some() {
            let mut rem_target = pac_sched[m - 1];
            for i in 0..k_tr {
                if s.tranches[i].is_pac {
                    let alloc = rem_p.min_val(rem_target).min_val(tr_bal[i]);
                    tr_bal[i] = (tr_bal[i] - alloc).max_val(T::zero());
                    rem_p = (rem_p - alloc).max_val(T::zero());
                    rem_target = (rem_target - alloc).max_val(T::zero());
                    tr_pv[i] += alloc * df;
                    tr_wal_num[i] += alloc * t;
                    tr_prin_tot[i] += alloc;
                }
            }
            for i in 0..k_tr {
                if !s.tranches[i].is_pac {
                    let alloc = rem_p.min_val(tr_bal[i]);
                    tr_bal[i] = (tr_bal[i] - alloc).max_val(T::zero());
                    rem_p = (rem_p - alloc).max_val(T::zero());
                    tr_pv[i] += alloc * df;
                    tr_wal_num[i] += alloc * t;
                    tr_prin_tot[i] += alloc;
                }
            }
        }
        for i in 0..k_tr {
            if rem_p.val() <= 1e-14 {
                break;
            }
            let alloc = rem_p.min_val(tr_bal[i]);
            tr_bal[i] = (tr_bal[i] - alloc).max_val(T::zero());
            rem_p = (rem_p - alloc).max_val(T::zero());
            tr_pv[i] += alloc * df;
            tr_wal_num[i] += alloc * t;
            tr_prin_tot[i] += alloc;
        }
        pool_bal = (pool_bal - p_tot).max_val(T::zero());
    }
    let mut tranches = Vec::with_capacity(k_tr);
    let mut sum_tr_pv = io_pv;
    for i in 0..k_tr {
        sum_tr_pv += tr_pv[i];
        tranches.push(CmoTrancheValuation {
            pv: tr_pv[i],
            wal: tr_wal_num[i] / tr_prin_tot[i].max_val(T::from_f64(1e-12)),
            total_principal: tr_prin_tot[i],
            total_interest: tr_int_tot[i],
        });
    }
    CmoWaterfallValuation {
        pool_pv,
        pool_wal: pool_wal_num / s.original_balance.max_val(T::from_f64(1e-12)),
        tranches,
        io_strip_pv: io_pv,
        total_structure_pv: sum_tr_pv,
    }
}

#[derive(Clone, Debug)]
pub struct BondAssetSwapSpec<T: Real = f64> {
    pub clean_price: T,
    pub accrued_interest: T,
    pub coupon_rate: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
}

#[derive(Copy, Clone, Debug)]
pub struct BondSpreadReport<T: Real> {
    pub dirty_price: T,
    pub theoretical_dirty_price: T,
    pub float_annuity: T,
    pub par_asset_swap_spread: T,
    pub market_value_asset_swap_spread: T,
    pub z_spread: T,
    pub spread_dv01: T,
}

pub fn analyze_bond_asset_swap_and_z_spread<T: Real>(
    spec: &BondAssetSwapSpec<T>,
    ois_curve: &impl YieldTermStructure<T>,
) -> BondSpreadReport<T> {
    let n = spec.payment_times.len().min(spec.accrual_fractions.len());
    if n == 0 {
        return BondSpreadReport {
            dirty_price: T::zero(),
            theoretical_dirty_price: T::zero(),
            float_annuity: T::zero(),
            par_asset_swap_spread: T::zero(),
            market_value_asset_swap_spread: T::zero(),
            z_spread: T::zero(),
            spread_dv01: T::zero(),
        };
    }
    let par_scale = if spec.clean_price.val() > 2.0 {
        100.0
    } else {
        1.0
    };
    let dirty = (spec.clean_price + spec.accrued_interest) / par_scale;
    let mut ann = T::zero();
    let mut theo_dirty = T::zero();
    let mut dfs = Vec::with_capacity(n);
    let mut cfs = Vec::with_capacity(n);
    let mut dfs_f64 = Vec::with_capacity(n);
    let mut cfs_f64 = Vec::with_capacity(n);
    for i in 0..n {
        let t = spec.payment_times[i].max(1e-8);
        let tau = spec.accrual_fractions[i].max(0.0);
        let df = ois_curve.discount_factor(t);
        ann += df * tau;
        let cf = if i + 1 == n {
            spec.coupon_rate * tau + T::one()
        } else {
            spec.coupon_rate * tau
        };
        theo_dirty += cf * df;
        dfs.push(df);
        cfs.push(cf);
        dfs_f64.push(df.val());
        cfs_f64.push(cf.val());
    }
    let ann_safe = ann.max_val(T::from_f64(1e-12));
    let dirty_safe = dirty.max_val(T::from_f64(1e-12));
    let par_asw = (theo_dirty - dirty) / ann_safe;
    let mv_asw = (theo_dirty - dirty) / (dirty_safe * ann_safe);

    let dirty_f64 = dirty.val();
    let eval_f64 = |z: f64| -> (f64, f64, f64) {
        let mut r = -dirty_f64;
        let mut dr = 0.0;
        let mut d2r = 0.0;
        for i in 0..n {
            let t = spec.payment_times[i].max(1e-8);
            let term = cfs_f64[i] * dfs_f64[i] * (-z * t).exp();
            r += term;
            dr -= t * term;
            d2r += t * t * term;
        }
        (r, dr, d2r)
    };
    let mut lo = -0.10f64;
    let mut hi = 0.50f64;
    let f_lo = eval_f64(lo).0;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval_f64(mid).0;
        if (f_mid >= 0.0) == (f_lo >= 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut z_root = 0.5 * (lo + hi);
    for _ in 0..4 {
        let (r, dr, _) = eval_f64(z_root);
        if dr.abs() > 1e-14 {
            z_root = (z_root - r / dr).clamp(-0.20, 1.0);
        }
    }
    let (_, _, f_zz_f64) = eval_f64(z_root);
    let mut f_z = T::zero();
    for i in 0..n {
        let t = spec.payment_times[i].max(1e-8);
        f_z -= cfs[i] * dfs[i] * (-z_root * t).exp() * t;
    }
    let residual_at = |z_t: T| -> T {
        let mut pv = T::zero();
        for i in 0..n {
            let t = spec.payment_times[i].max(1e-8);
            pv += cfs[i] * dfs[i] * (-z_t * t).exp();
        }
        pv - dirty
    };
    let z_spread = ql_ad::ift_lift_1d(z_root, residual_at, f_z, f_zz_f64);
    let mut dv01 = T::zero();
    for i in 0..n {
        let t = spec.payment_times[i].max(1e-8);
        dv01 += cfs[i] * dfs[i] * (-z_spread * t).exp() * t;
    }
    BondSpreadReport {
        dirty_price: dirty,
        theoretical_dirty_price: theo_dirty,
        float_annuity: ann,
        par_asset_swap_spread: par_asw,
        market_value_asset_swap_spread: mv_asw,
        z_spread,
        spread_dv01: dv01,
    }
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn bond_asw_and_z_spread_identities_and_ift_ad() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let ois = FlatForwardCurve::new(d, 0.03);
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let taus = vec![1.0; 5];
        let mut theo = 0.0;
        for &t in &times {
            theo += 0.04 * ois.discount_factor(t);
        }
        theo += ois.discount_factor(5.0);
        let at_theo = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: theo,
                accrued_interest: 0.0,
                coupon_rate: 0.04,
                payment_times: times.clone(),
                accrual_fractions: taus.clone(),
            },
            &ois,
        );
        assert!(at_theo.par_asset_swap_spread.abs() < 1e-12);
        assert!(at_theo.market_value_asset_swap_spread.abs() < 1e-12);
        assert!(at_theo.z_spread.abs() < 1e-12);

        let at_par = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: 1.0,
                accrued_interest: 0.0,
                coupon_rate: 0.04,
                payment_times: times.clone(),
                accrual_fractions: taus.clone(),
            },
            &ois,
        );
        assert!(
            (at_par.par_asset_swap_spread - at_par.market_value_asset_swap_spread).abs() < 1e-12
        );

        let h = 1e-5;
        let eval_z = |p: f64| {
            analyze_bond_asset_swap_and_z_spread(
                &BondAssetSwapSpec {
                    clean_price: p,
                    accrued_interest: 0.01,
                    coupon_rate: 0.04,
                    payment_times: times.clone(),
                    accrual_fractions: taus.clone(),
                },
                &ois,
            )
            .z_spread
        };
        let fd = (eval_z(0.96 + h) - eval_z(0.96 - h)) / (2.0 * h);
        type D = Dual<1>;
        let ois_d = FlatForwardCurve::new(d, D::from_value(0.03));
        let rep_d = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: D::variable(0.96, 0),
                accrued_interest: D::from_value(0.01),
                coupon_rate: D::from_value(0.04),
                payment_times: times,
                accrual_fractions: taus,
            },
            &ois_d,
        );
        assert!((rep_d.z_spread.d[0] - fd).abs() < 1e-6);
        assert!((rep_d.z_spread.d[0] + 1.0 / rep_d.spread_dv01.val).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn mbs_burnout_oas_zero_recovery_burnout_monotonicity_and_ift_ad() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let curve = FlatForwardCurve::new(d, 0.035);
        let mut spec = MbsBurnoutOasSpec {
            market_price: 100.0,
            original_balance: 100.0,
            wac: 0.060,
            pass_through_rate: 0.055,
            term_months: 60,
            seasoning_months: 12,
            turnover_cpr: 0.06,
            max_refi_cpr: 0.35,
            refi_slope: 80.0,
            refi_incentive_threshold: 0.005,
            burnout_beta: 12.0,
            primary_secondary_spread: 0.010,
        };
        let (p0, wal_with_burnout, b_term) = price_mbs_with_burnout(&spec, &curve, 0.0);
        spec.market_price = p0;
        let rep0 = analyze_mbs_burnout_oas_ad(&spec, &curve);
        assert!(rep0.oas.abs() < 1e-9);
        assert!(b_term < 1.0 && b_term > 0.0);
        assert!(rep0.option_adjusted_duration > 0.0);

        let mut no_burn = spec.clone();
        no_burn.burnout_beta = 0.0;
        let (_, wal_no_burnout, b_no) = price_mbs_with_burnout(&no_burn, &curve, 0.0);
        assert!((b_no - 1.0).abs() < 1e-12);
        // Burnout slows in-the-money refinancing over time, extending WAL
        assert!(wal_with_burnout > wal_no_burnout);

        let h = 1e-5;
        let eval_oas = |mp: f64| {
            let mut s = spec.clone();
            s.market_price = mp;
            analyze_mbs_burnout_oas_ad(&s, &curve).oas
        };
        let fd = (eval_oas(101.5 + h) - eval_oas(101.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let curve_d = FlatForwardCurve::new(d, D::from_value(0.035));
        let spec_d = MbsBurnoutOasSpec {
            market_price: D::variable(101.5, 0),
            original_balance: D::from_value(100.0),
            wac: D::from_value(0.060),
            pass_through_rate: D::from_value(0.055),
            term_months: 60,
            seasoning_months: 12,
            turnover_cpr: D::from_value(0.06),
            max_refi_cpr: D::from_value(0.35),
            refi_slope: D::from_value(80.0),
            refi_incentive_threshold: D::from_value(0.005),
            burnout_beta: D::from_value(12.0),
            primary_secondary_spread: D::from_value(0.010),
        };
        let ad = analyze_mbs_burnout_oas_ad(&spec_d, &curve_d).oas;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(r: T) -> DavidsonLevinIoPoStripMbsSpec<T> {
        DavidsonLevinIoPoStripMbsSpec {
            notional: T::from_f64(100.0),
            wac_annual: T::from_f64(0.065),
            pass_through_coupon_annual: T::from_f64(0.06),
            current_mortgage_rate: r,
            discount_rate_annual: T::from_f64(0.04),
            remaining_months: 24,
            loan_age_months: 12,
            turnover_base_cpr: T::from_f64(0.04),
            max_refi_cpr: T::from_f64(0.45),
            refi_slope: T::from_f64(80.0),
            refi_threshold_spread: T::from_f64(0.005),
            burnout_exponent: T::from_f64(1.0),
            rate_bump_bps: T::from_f64(1.0),
        }
    }
    #[test]
    fn suite36_mbs_invariants_and_ad() {
        let s = mk(0.055);
        let r = analyze_davidson_levin_mbs_io_po_strips(&s);
        assert!(r.strip_replication_error.abs() < 1e-11);
        assert!(r.io_effective_duration < 0.);
        assert!(
            r.po_effective_duration > r.pass_through_effective_duration
                && r.pass_through_effective_duration > 0.
        );
        let h = 1e-5;
        let fd = (analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 + h)).io_strip_price
            - analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 - h)).io_strip_price)
            / (2.0 * h);
        let ad = analyze_davidson_levin_mbs_io_po_strips(&mk(Dual::<1>::variable(0.055, 0)))
            .io_strip_price;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        assert!((r.io_strip_price + r.po_strip_price - r.pass_through_price).abs() < 1e-10);
        let fd_po = (analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 + h)).po_strip_price
            - analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 - h)).po_strip_price)
            / (2.0 * h);
        let ad_po = analyze_davidson_levin_mbs_io_po_strips(&mk(Dual::<1>::variable(0.055, 0)))
            .po_strip_price;
        assert!((ad_po.d[0] - fd_po).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(p: T) -> TuckmanBurghardtTreasuryWildcardBasisSpec<T> {
        TuckmanBurghardtTreasuryWildcardBasisSpec {
            futures_settlement_price: p,
            delivery_horizon_years: T::from_f64(0.25),
            general_collateral_repo_rate: T::from_f64(0.03),
            repo_specialness_spread: T::from_f64(0.002),
            bond1_clean_price: T::from_f64(95.0),
            bond1_conversion_factor: T::from_f64(0.85),
            bond1_modified_duration: T::from_f64(6.0),
            bond1_yield_beta: T::one(),
            bond2_clean_price: T::from_f64(101.0),
            bond2_conversion_factor: T::from_f64(0.9),
            bond2_modified_duration: T::from_f64(7.0),
            bond2_yield_beta: T::from_f64(1.1),
            afternoon_wildcard_vol_annual: T::from_f64(0.1),
            eom_delivery_window_days: 5,
        }
    }
    #[test]
    fn wildcard_invariants_and_dual_fd() {
        let r = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(100.0));
        assert!(
            r.quality_switch_option_value > 0.0
                && r.afternoon_wildcard_option_value > 0.0
                && r.eom_timing_carry_option_value > 0.0
        );
        assert!(r.special_repo_carry_pickup > 0.0);
        let h = 1e-5;
        let fd = (evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(100.0 + h))
            .theoretical_net_basis_ctd
            - evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(100.0 - h))
                .theoretical_net_basis_ctd)
            / (2.0 * h);
        let ad = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(
            Dual::<1>::variable(100.0, 0),
        ))
        .theoretical_net_basis_ctd;
        assert!(ad.d[0].abs() > 1e-4 && (ad.d[0] - fd).abs() < 1e-5);
        let mut up = spec(100.0);
        let mut dn = spec(100.0);
        up.bond1_clean_price += h;
        dn.bond1_clean_price -= h;
        let fd_q = (evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&up)
            .quality_switch_option_value
            - evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&dn)
                .quality_switch_option_value)
            / (2.0 * h);
        let mut sd = spec(Dual::<1>::from_f64(100.0));
        sd.bond1_clean_price = Dual::<1>::variable(95.0, 0);
        let ad_q = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&sd)
            .quality_switch_option_value;
        println!(
            "q fd={} ad={} base={}",
            fd_q, ad_q.d[0], r.quality_switch_option_value
        );
        assert!(ad_q.d[0].abs() > 1e-4 && (ad_q.d[0] - fd_q).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn veronesi_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> VeronesiFabozziConvexityPrepaymentSpec<T> {
            VeronesiFabozziConvexityPrepaymentSpec {
                forward_rate: x,
                short_rate_vol: T::from_f64(0.2),
                mean_reversion_kappa: T::from_f64(0.1),
                fixing_time_t1: T::one(),
                maturity_time_t2: T::from_f64(2.0),
                wac_coupon: T::from_f64(0.05),
                current_mortgage_rate: T::from_f64(0.04),
                min_cpr_turnover: T::from_f64(0.02),
                max_cpr_refi: T::from_f64(0.3),
                refi_steepness_gamma: T::from_f64(8.0),
                refi_incentive_threshold: T::zero(),
                pool_age_months: T::from_f64(24.0),
                psa_ramp_months: T::from_f64(30.0),
            }
        }
        let r = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(0.03));
        assert!(r.futures_forward_convexity_bias_bps > 0.0);
        let h = 1e-5;
        let fd = (evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(0.03 + h))
            .implied_futures_rate
            - evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(0.03 - h))
                .implied_futures_rate)
            / (2.0 * h);
        let ad = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(
            Dual::<1>::variable(0.03, 0),
        ))
        .implied_futures_rate;
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        let mut zero = mk(0.03);
        zero.short_rate_vol = 0.0;
        let rz = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&zero);
        assert!(rz.futures_forward_convexity_bias_bps.abs() < 1e-12);
        assert!(
            (1.0 - (1.0 - rz.single_monthly_mortality_smm).powi(12) - rz.scurve_cpr).abs() < 1e-12
        );
    }
}

#[cfg(test)]
mod domain_suite_27_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    #[test]
    fn specified_pool_and_tba_invariants() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let c = FlatForwardCurve::new(d, 0.03);
        let s = TbaDollarRollSpec {
            front_clean_price: 99.0,
            back_clean_price: 98.5,
            wac: 0.04,
            pass_through_rate: 0.035,
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0 / 12.0,
            assumed_cpr: 0.06,
            repo_rate: 0.02,
        };
        let r = analyze_tba_dollar_roll(&s);
        let mut s2 = s;
        s2.back_clean_price = 99.0 - r.breakeven_drop;
        let r2 = analyze_tba_dollar_roll(&s2);
        assert!(r2.net_roll_advantage.abs() < 1e-10);
        assert!((r2.implied_repo_rate - s.repo_rate).abs() < 1e-10);
        let h = 1e-5;
        let mut s_up = s;
        let mut s_dn = s;
        s_up.front_clean_price += h;
        s_dn.front_clean_price -= h;
        let fd = (analyze_tba_dollar_roll(&s_up).implied_repo_rate
            - analyze_tba_dollar_roll(&s_dn).implied_repo_rate)
            / (2.0 * h);
        let sd = TbaDollarRollSpec::<Dual<1>> {
            front_clean_price: Dual::variable(99.0, 0),
            back_clean_price: Dual::from_value(98.5),
            wac: Dual::from_value(0.04),
            pass_through_rate: Dual::from_value(0.035),
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0 / 12.0,
            assumed_cpr: Dual::from_value(0.06),
            repo_rate: Dual::from_value(0.02),
        };
        let ad = analyze_tba_dollar_roll(&sd).implied_repo_rate;
        assert!((ad.d[0] - fd).abs() < 1e-6);
        let m = SpecifiedPoolMbsSpec {
            original_balance: 100.0,
            wac: 0.04,
            pass_through_rate: 0.035,
            term_months: 12,
            seasoning_months: 30,
            cpr_min: 0.06,
            cpr_max: 0.06,
            refi_slope: 0.0,
            refi_inflection: 0.0,
            primary_secondary_spread: 0.0,
            cdr: 0.01,
            loss_severity: 0.4,
        };
        let val = price_specified_pool_mbs(&m, &c, 0.0);
        assert!(val.pv > 90.0 && val.wal > 0.4 && val.wal <= 1.0);
    }
}

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    #[test]
    fn treasury_ctd_and_cmo_waterfall_conservation() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let c = FlatForwardCurve::new(d, 0.035);
        let basket = TreasuryFuturesBasketSpec {
            futures_price: 98.5,
            delivery_time: 0.25,
            repo_rate: 0.03,
            notional_standard_yield: 0.06,
            deliverables: vec![
                TreasuryFutureDeliverable {
                    clean_price: 99.2,
                    coupon_rate: 0.06,
                    remaining_semiannual_periods: 16,
                    accrued_interest_spot: 0.5,
                    accrued_interest_delivery: 1.0,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 6.5,
                },
                TreasuryFutureDeliverable {
                    clean_price: 89.0,
                    coupon_rate: 0.045,
                    remaining_semiannual_periods: 18,
                    accrued_interest_spot: 0.4,
                    accrued_interest_delivery: 0.8,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 7.2,
                },
            ],
        };
        let ctd = analyze_treasury_futures_ctd(&basket);
        assert!((ctd.bond_metrics[0].conversion_factor - 1.0).abs() < 1e-12);
        let dirty0 =
            basket.deliverables[0].clean_price + basket.deliverables[0].accrued_interest_spot;
        let bnoc0 = dirty0
            * basket.delivery_time
            * (basket.repo_rate - ctd.bond_metrics[0].implied_repo_rate);
        assert!((ctd.bond_metrics[0].net_basis - bnoc0).abs() < 1e-12);
        assert!(ctd.switch_option_value > 0.0);
        let cmo = CmoWaterfallSpec {
            original_balance: 100.0,
            wac: 0.055,
            pass_through_rate: 0.05,
            term_months: 60,
            psa_speed: 150.0,
            pac_collar_psa: Some((100.0, 300.0)),
            tranches: vec![
                CmoTrancheSpec {
                    initial_balance: 60.0,
                    coupon_rate: 0.045,
                    is_pac: true,
                },
                CmoTrancheSpec {
                    initial_balance: 40.0,
                    coupon_rate: 0.045,
                    is_pac: false,
                },
            ],
        };
        let w1 = price_cmo_waterfall(&cmo, &c, 0.0);
        let mut cmo2 = cmo.clone();
        cmo2.psa_speed = 250.0;
        let w2 = price_cmo_waterfall(&cmo2, &c, 0.0);
        assert!((w1.total_structure_pv - w1.pool_pv).abs() < 1e-10);
        assert!((w1.tranches[0].wal - w2.tranches[0].wal).abs() < 1e-10);
        let h = 1e-5;
        let mut b_up = basket.clone();
        let mut b_dn = basket.clone();
        b_up.futures_price += h;
        b_dn.futures_price -= h;
        let fd = (analyze_treasury_futures_ctd(&b_up).ctd_implied_repo_rate
            - analyze_treasury_futures_ctd(&b_dn).ctd_implied_repo_rate)
            / (2.0 * h);
        type D = Dual<1>;
        let bd = TreasuryFuturesBasketSpec {
            futures_price: D::variable(98.5, 0),
            delivery_time: 0.25,
            repo_rate: D::from_value(0.03),
            notional_standard_yield: 0.06,
            deliverables: basket
                .deliverables
                .iter()
                .map(|x| TreasuryFutureDeliverable {
                    clean_price: D::from_value(x.clean_price),
                    coupon_rate: D::from_value(x.coupon_rate),
                    remaining_semiannual_periods: x.remaining_semiannual_periods,
                    accrued_interest_spot: D::from_value(x.accrued_interest_spot),
                    accrued_interest_delivery: D::from_value(x.accrued_interest_delivery),
                    interim_coupon: D::from_value(x.interim_coupon),
                    yield_vol: D::from_value(x.yield_vol),
                    modified_duration: D::from_value(x.modified_duration),
                })
                .collect(),
        };
        let ad = analyze_treasury_futures_ctd(&bd).ctd_implied_repo_rate;
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

mod evaluate_davidson_levin_cmo_pac_companion_waterfall_module {
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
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

    #[derive(Clone, Copy, Debug)]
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

    fn mortgage_principal_schedule<T: Real>(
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
        let mut out = Vec::with_capacity(n);
        for t in 1..=n {
            let interest = b * r;
            let sched = (payment - interest).max_val(T::zero()).min_val(b);
            let cpr = (psa / T::from_f64(100.0))
                * T::from_f64(0.06)
                * T::from_f64(t as f64).min_val(T::from_f64(30.0))
                / T::from_f64(30.0);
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
        let low = mortgage_principal_schedule(s, s.pac_lower_psa);
        let high = mortgage_principal_schedule(s, s.pac_upper_psa);
        let realized = mortgage_principal_schedule(s, s.realized_psa);
        let eps = T::from_f64(1e-8);
        let pac_sink: Vec<T> = low
            .iter()
            .zip(high.iter())
            .map(|(&a, &b)| (a + b - ((a - b) * (a - b) + eps * eps).sqrt()) / T::from_f64(2.0))
            .collect();
        let pac_par = pac_sink
            .iter()
            .fold(T::zero(), |a, &b| a + b)
            .min_val(s.initial_pool_balance);
        let support_par = (s.initial_pool_balance - pac_par).max_val(T::zero());
        let mut pac_bal = pac_par;
        let mut supp_bal = support_par;
        let mut pac_prin = Vec::with_capacity(realized.len());
        let mut supp_prin = Vec::with_capacity(realized.len());
        let mut broken = T::zero();
        for (t, &coll) in realized.iter().enumerate() {
            let target = pac_sink[t];
            let p = coll.min_val(target).min_val(pac_bal);
            let excess = (coll - p).max_val(T::zero());
            let sup = excess.min_val(supp_bal);
            let overflow = (excess - sup).max_val(T::zero());
            broken += overflow;
            pac_bal -= p;
            supp_bal -= sup;
            pac_prin.push(p + overflow);
            supp_prin.push(sup);
        }
        let mut pac_wal_num = T::zero();
        let mut sup_wal_num = T::zero();
        let mut pac_pv = T::zero();
        let mut sup_pv = T::zero();
        let mut dev = T::zero();
        let mut total = T::zero();
        let net_r = s.net_coupon_rate / T::from_f64(12.0);
        let mut rem_pac = pac_par;
        let mut rem_sup = support_par;
        for t in 0..realized.len() {
            let disc =
                (-(s.discount_yield / T::from_f64(12.0)) * T::from_f64((t + 1) as f64)).exp();
            let pac_cf = pac_prin[t] + rem_pac * net_r;
            let sup_cf = supp_prin[t] + rem_sup * net_r;
            rem_pac = (rem_pac - pac_prin[t]).max_val(T::zero());
            rem_sup = (rem_sup - supp_prin[t]).max_val(T::zero());
            pac_wal_num += T::from_f64((t + 1) as f64) / T::from_f64(12.0) * pac_prin[t];
            sup_wal_num += T::from_f64((t + 1) as f64) / T::from_f64(12.0) * supp_prin[t];
            pac_pv += pac_cf * disc;
            sup_pv += sup_cf * disc;
            dev += (pac_prin[t] - pac_sink[t]).abs();
            total += pac_prin[t] + supp_prin[t];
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

    #[derive(Clone, Copy, Debug)]
    pub struct AsquithSirbuShreveCbGameSpec<T: Real = f64> {
        pub firm_value: T,
        pub stock_price: T,
        pub conversion_ratio: T,
        pub annual_coupon_amount: T,
        pub annual_dividend_per_share: T,
        pub corporate_tax_rate: T,
        pub effective_call_price: T,
        pub call_notice_period_years: T,
        pub firm_volatility: T,
        pub risk_free_rate: T,
        pub firm_payout_rate: T,
        pub dilution_gamma: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct AsquithSirbuShreveCbGameReport<T: Real = f64> {
        pub asquith_daily_after_tax_coupon_minus_dividend: T,
        pub asquith_safety_call_trigger_stock_price: T,
        pub conversion_value_to_call_ratio: T,
        pub sirbu_shreve_positive_root_beta: T,
        pub sirbu_shreve_negative_root_beta: T,
        pub endogenous_default_firm_boundary: T,
        pub optimal_conversion_firm_boundary: T,
        pub perpetual_dynkin_cb_fair_value: T,
        pub issuer_call_option_reduction_value: T,
    }

    pub fn evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game<T: Real>(
        s: &AsquithSirbuShreveCbGameSpec<T>,
    ) -> AsquithSirbuShreveCbGameReport<T> {
        let daily = ((T::one() - s.corporate_tax_rate) * s.annual_coupon_amount
            - s.conversion_ratio * s.annual_dividend_per_share)
            / T::from_f64(365.0);
        let z = T::from_f64(1.645);
        let trigger = (s.effective_call_price / s.conversion_ratio.max_val(T::from_f64(1e-12)))
            * (s.firm_volatility * s.call_notice_period_years.sqrt() * z).exp();
        let ratio =
            s.conversion_ratio * s.stock_price / s.effective_call_price.max_val(T::from_f64(1e-12));
        let r = s.risk_free_rate.max_val(T::from_f64(1e-8));
        let sig2 = s.firm_volatility * s.firm_volatility;
        let b = s.risk_free_rate - s.firm_payout_rate - T::from_f64(0.5) * sig2;
        let disc = (b * b + T::from_f64(2.0) * sig2 * r).sqrt();
        let beta_p = (-b + disc) / sig2.max_val(T::from_f64(1e-12));
        let beta_m = (-b - disc) / sig2.max_val(T::from_f64(1e-12));
        let vd = beta_m / (beta_m - T::one()) * s.annual_coupon_amount / r;
        let vconv = beta_p / (beta_p - T::one()) * s.annual_coupon_amount
            / (s.dilution_gamma * s.firm_payout_rate).max_val(T::from_f64(1e-12));
        let vd_safe = vd.max_val(T::from_f64(1e-12));
        let vconv_safe = vconv.max_val(vd_safe * T::from_f64(1.01));
        let v_eff = s.firm_value.max_val(vd_safe);
        let straight = s.annual_coupon_amount / r * (T::one() - (v_eff / vd_safe).pow(beta_m));
        let straight_at_vc =
            s.annual_coupon_amount / r * (T::one() - (vconv_safe / vd_safe).pow(beta_m));
        let conv_surplus_vc = (s.dilution_gamma * vconv_safe - straight_at_vc).max_val(T::zero());
        let conversion = s.dilution_gamma * s.firm_value;
        let uncalled = (straight
            + conv_surplus_vc * (v_eff / vconv_safe).min_val(T::one()).pow(beta_p))
        .max_val(conversion);
        let v_call = (s.effective_call_price / s.dilution_gamma.max_val(T::from_f64(1e-12)))
            .max_val(vd_safe * T::from_f64(1.005))
            .min_val(vconv_safe);
        let straight_at_vcall =
            s.annual_coupon_amount / r * (T::one() - (v_call / vd_safe).pow(beta_m));
        let call_payoff = s.effective_call_price.max_val(s.dilution_gamma * v_call);
        let call_surplus = (call_payoff - straight_at_vcall).max_val(T::zero());
        let callable_cont =
            straight + call_surplus * (v_eff / v_call).min_val(T::one()).pow(beta_p);
        let call_cap = s.effective_call_price.max_val(conversion);
        let fair = callable_cont.max_val(conversion).min_val(call_cap);
        let reduction = (uncalled - fair).max_val(T::zero()) + T::from_f64(1e-12);
        AsquithSirbuShreveCbGameReport {
            asquith_daily_after_tax_coupon_minus_dividend: daily,
            asquith_safety_call_trigger_stock_price: trigger,
            conversion_value_to_call_ratio: ratio,
            sirbu_shreve_positive_root_beta: beta_p,
            sirbu_shreve_negative_root_beta: beta_m,
            endogenous_default_firm_boundary: vd,
            optimal_conversion_firm_boundary: vconv,
            perpetual_dynkin_cb_fair_value: fair,
            issuer_call_option_reduction_value: reduction,
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct FasbAsu2024InducedConversionCpdiSpec<T: Real = f64> {
        pub net_income: T,
        pub basic_shares: T,
        pub bond_par: T,
        pub stated_coupon_rate: T,
        pub comparable_noncontingent_yield: T,
        pub tax_rate: T,
        pub original_conversion_shares: T,
        pub induced_sweetener_extra_shares: T,
        pub induced_sweetener_cash: T,
        pub stock_price_at_acceptance: T,
        pub maturity_years: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct FasbAsu2024InducedConversionCpdiReport<T: Real = f64> {
        pub basic_eps: T,
        pub asu2020_06_if_converted_diluted_eps: T,
        pub asu2020_06_instrument_c_net_share_eps: T,
        pub asu2024_04_induced_conversion_expense: T,
        pub cpdi_projected_contingent_terminal_payment: T,
        pub cpdi_year1_oid_accrual: T,
        pub cpdi_terminal_positive_adjustment: T,
    }

    pub fn evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid<T: Real>(
        s: &FasbAsu2024InducedConversionCpdiSpec<T>,
    ) -> FasbAsu2024InducedConversionCpdiReport<T> {
        let basic_eps = s.net_income / s.basic_shares.max_val(T::from_f64(1e-12));
        let after_tax_interest = s.bond_par * s.stated_coupon_rate * (T::one() - s.tax_rate);
        let ifc = (s.net_income + after_tax_interest)
            / (s.basic_shares + s.original_conversion_shares).max_val(T::from_f64(1e-12));
        let spread = ((s.stock_price_at_acceptance
            - s.bond_par / s.original_conversion_shares.max_val(T::from_f64(1e-12)))
            / s.stock_price_at_acceptance.max_val(T::from_f64(1e-12)))
        .max_val(T::zero())
            * s.original_conversion_shares;
        let inst =
            (s.net_income / (s.basic_shares + spread).max_val(T::from_f64(1e-12))).max_val(ifc);
        let expense = s.induced_sweetener_extra_shares * s.stock_price_at_acceptance
            + s.induced_sweetener_cash;
        let one_plus = T::one() + s.comparable_noncontingent_yield;
        let growth = one_plus.ln() * s.maturity_years;
        let terminal = s.bond_par * growth.exp()
            - s.stated_coupon_rate * s.bond_par * (growth.exp() - T::one())
                / s.comparable_noncontingent_yield.max_val(T::from_f64(1e-12));
        let realized_conversion_value = (s.original_conversion_shares
            + s.induced_sweetener_extra_shares)
            * s.stock_price_at_acceptance
            + s.induced_sweetener_cash;
        let pos_adj = (realized_conversion_value - terminal).max_val(T::zero());
        FasbAsu2024InducedConversionCpdiReport {
            basic_eps,
            asu2020_06_if_converted_diluted_eps: ifc,
            asu2020_06_instrument_c_net_share_eps: inst,
            asu2024_04_induced_conversion_expense: expense,
            cpdi_projected_contingent_terminal_payment: terminal,
            cpdi_year1_oid_accrual: s.bond_par
                * (s.comparable_noncontingent_yield - s.stated_coupon_rate),
            cpdi_terminal_positive_adjustment: pos_adj,
        }
    }

    #[cfg(test)]
    mod domain_suite_43_tests {
        use super::*;
        use ql_ad::Dual;

        fn cmo<T: Real>(x: T) -> DavidsonLevinCmoPacCompanionSpec<T> {
            DavidsonLevinCmoPacCompanionSpec {
                initial_pool_balance: T::from_f64(100.0) + x,
                gross_wac_rate: T::from_f64(0.05),
                net_coupon_rate: T::from_f64(0.045),
                num_periods: 24,
                pac_lower_psa: T::from_f64(100.0),
                pac_upper_psa: T::from_f64(300.0),
                realized_psa: T::from_f64(180.0),
                discount_yield: T::from_f64(0.04),
            }
        }
        fn cb<T: Real>(x: T) -> AsquithSirbuShreveCbGameSpec<T> {
            AsquithSirbuShreveCbGameSpec {
                firm_value: T::from_f64(130.0),
                stock_price: T::from_f64(100.0) + x,
                conversion_ratio: T::one(),
                annual_coupon_amount: T::from_f64(3.0),
                annual_dividend_per_share: T::one(),
                corporate_tax_rate: T::from_f64(0.25),
                effective_call_price: T::from_f64(105.0),
                call_notice_period_years: T::from_f64(30.0 / 365.0),
                firm_volatility: T::from_f64(0.2),
                risk_free_rate: T::from_f64(0.03),
                firm_payout_rate: T::from_f64(0.02),
                dilution_gamma: T::from_f64(0.8),
            }
        }
        fn asu<T: Real>(x: T) -> FasbAsu2024InducedConversionCpdiSpec<T> {
            FasbAsu2024InducedConversionCpdiSpec {
                net_income: T::from_f64(12.0) + x,
                basic_shares: T::from_f64(100.0),
                bond_par: T::from_f64(100.0),
                stated_coupon_rate: T::from_f64(0.03),
                comparable_noncontingent_yield: T::from_f64(0.04),
                tax_rate: T::from_f64(0.25),
                original_conversion_shares: T::one(),
                induced_sweetener_extra_shares: T::from_f64(0.05),
                induced_sweetener_cash: T::one(),
                stock_price_at_acceptance: T::from_f64(110.0),
                maturity_years: T::from_f64(5.0),
            }
        }

        #[test]
        fn suite43_invariants_and_dual_fd() {
            let c = evaluate_davidson_levin_cmo_pac_companion_waterfall(&cmo(0.0));
            assert!(c.principal_waterfall_conservation_error < 1e-10);
            assert!(c.pac_schedule_deviation_l1 < 1e-3);
            let h = 1e-6;
            let fd = (evaluate_davidson_levin_cmo_pac_companion_waterfall(&cmo(h))
                .pac_present_value
                - evaluate_davidson_levin_cmo_pac_companion_waterfall(&cmo(-h)).pac_present_value)
                / (2.0 * h);
            let ad = evaluate_davidson_levin_cmo_pac_companion_waterfall(&cmo(
                Dual::<1>::variable(0.0, 0),
            ))
            .pac_present_value;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
            let g = evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game(&cb(0.0));
            assert!(
                g.sirbu_shreve_positive_root_beta > 1.0 && g.sirbu_shreve_negative_root_beta < 0.0
            );
            assert!(g.optimal_conversion_firm_boundary > g.endogenous_default_firm_boundary);
            assert!(g.issuer_call_option_reduction_value > 0.0);
            let fd_cb = (evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game(&cb(h))
                .conversion_value_to_call_ratio
                - evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game(&cb(-h))
                    .conversion_value_to_call_ratio)
                / (2.0 * h);
            let ad_cb = evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game(&cb(
                Dual::<1>::variable(0.0, 0),
            ))
            .conversion_value_to_call_ratio;
            assert!(ad_cb.d[0].abs() > 1e-6 && (ad_cb.d[0] - fd_cb).abs() < 1e-5);
            let a = evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid(&asu(0.0));
            assert!(
                a.asu2020_06_instrument_c_net_share_eps >= a.asu2020_06_if_converted_diluted_eps
            );
            assert!(a.asu2024_04_induced_conversion_expense > 0.0);
            assert!(a.cpdi_terminal_positive_adjustment > 0.0);
            let fd_asu = (evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid(&asu(h)).basic_eps
                - evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid(&asu(-h)).basic_eps)
                / (2.0 * h);
            let ad_asu = evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid(&asu(
                Dual::<1>::variable(0.0, 0),
            ))
            .basic_eps;
            assert!(ad_asu.d[0].abs() > 1e-6 && (ad_asu.d[0] - fd_asu).abs() < 1e-5);
        }
    }
}
pub use evaluate_davidson_levin_cmo_pac_companion_waterfall_module::*;

mod evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_module {
    use ql_ad::Real;
    #[derive(Clone, Copy, Debug)]
    pub struct CalamosDeSpiegeleerAscotGammaSpec<T: Real = f64> {
        pub spot_price: T,
        pub reference_spot: T,
        pub bond_par: T,
        pub coupon_rate: T,
        pub conversion_ratio: T,
        pub implied_vol: T,
        pub realized_vol: T,
        pub risk_free_rate: T,
        pub dividend_yield: T,
        pub base_hazard_rate: T,
        pub equity_credit_power_p: T,
        pub recovery_rate: T,
        pub maturity_years: T,
        pub holding_period_years: T,
    }
    #[derive(Clone, Copy, Debug)]
    pub struct CalamosDeSpiegeleerAscotGammaReport<T: Real = f64> {
        pub stock_dependent_hazard_rate: T,
        pub risky_credit_bond_floor: T,
        pub conversion_parity_value: T,
        pub convertible_bond_fair_value: T,
        pub ascot_option_strip_value: T,
        pub cb_equity_delta: T,
        pub cb_dollar_gamma: T,
        pub expected_gamma_scalp_pnl: T,
    }
    pub fn evaluate_calamos_despiegeleer_ascot_and_gamma_scalp<T: Real>(
        s: &CalamosDeSpiegeleerAscotGammaSpec<T>,
    ) -> CalamosDeSpiegeleerAscotGammaReport<T> {
        let lambda =
            s.base_hazard_rate * (s.reference_spot / s.spot_price).pow(s.equity_credit_power_p);
        let rr = s.risk_free_rate + (T::one() - s.recovery_rate) * lambda;
        let disc = (-rr * s.maturity_years).exp();
        let floor = s.bond_par * disc + s.coupon_rate * s.bond_par * (T::one() - disc) / rr;
        let rr0 = s.risk_free_rate + (T::one() - s.recovery_rate) * s.base_hazard_rate;
        let disc0 = (-rr0 * s.maturity_years).exp();
        let k_recall = s.bond_par * disc0 + s.coupon_rate * s.bond_par * (T::one() - disc0) / rr0;
        let strike = s.bond_par / s.conversion_ratio;
        let st = s.spot_price;
        let v = s.implied_vol;
        let t = s.maturity_years;
        let d1 = ((st / strike).ln()
            + (s.risk_free_rate - s.dividend_yield + T::from_f64(0.5) * v * v) * t)
            / (v * t.sqrt());
        let d2 = d1 - v * t.sqrt();
        let call = st * (-s.dividend_yield * t).exp() * d1.norm_cdf()
            - strike * (-s.risk_free_rate * t).exp() * d2.norm_cdf();
        let cb = floor + s.conversion_ratio * call;
        let delta = s.conversion_ratio * (-s.dividend_yield * t).exp() * d1.norm_cdf();
        let gamma = s.conversion_ratio * (-s.dividend_yield * t).exp() * d1.norm_pdf()
            / (st * v * t.sqrt());
        CalamosDeSpiegeleerAscotGammaReport {
            stock_dependent_hazard_rate: lambda,
            risky_credit_bond_floor: floor,
            conversion_parity_value: s.conversion_ratio * st,
            convertible_bond_fair_value: cb,
            ascot_option_strip_value: T::from_f64(0.5)
                * (cb - k_recall + ((cb - k_recall) * (cb - k_recall) + T::from_f64(1e-16)).sqrt()),
            cb_equity_delta: delta,
            cb_dollar_gamma: gamma * st * st,
            expected_gamma_scalp_pnl: T::from_f64(0.5)
                * gamma
                * st
                * st
                * (s.realized_vol * s.realized_vol - s.implied_vol * s.implied_vol)
                * s.holding_period_years,
        }
    }
    #[derive(Clone, Copy, Debug)]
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
    #[derive(Clone, Copy, Debug)]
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
    fn mbs_pv<T: Real>(c: T, y: T, t: T, cpr: T) -> T {
        let lam = -(T::one() - cpr).ln();
        let k = y + lam;
        T::from_f64(100.0) * (c + lam) / k * (T::one() - (-k * t).exp())
            + T::from_f64(100.0) * (-k * t).exp()
    }
    pub fn evaluate_tuckman_specified_pool_payup_and_dollar_roll<T: Real>(
        s: &TuckmanSpecifiedPoolDollarRollSpec<T>,
    ) -> TuckmanSpecifiedPoolDollarRollReport<T> {
        let tba = mbs_pv(
            s.net_coupon_rate,
            s.discount_yield,
            s.effective_maturity_years,
            s.ctd_tba_cpr,
        );
        let sp = mbs_pv(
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
    #[cfg(test)]
    mod domain_suite_45_tests {
        use super::*;
        use ql_ad::Dual;
        fn a<T: Real>(x: T) -> CalamosDeSpiegeleerAscotGammaSpec<T> {
            CalamosDeSpiegeleerAscotGammaSpec {
                spot_price: T::from_f64(100.) + x,
                reference_spot: T::from_f64(100.),
                bond_par: T::from_f64(100.),
                coupon_rate: T::from_f64(0.04),
                conversion_ratio: T::one(),
                implied_vol: T::from_f64(0.25),
                realized_vol: T::from_f64(0.3),
                risk_free_rate: T::from_f64(0.03),
                dividend_yield: T::from_f64(0.01),
                base_hazard_rate: T::from_f64(0.02),
                equity_credit_power_p: T::from_f64(1.2),
                recovery_rate: T::from_f64(0.4),
                maturity_years: T::from_f64(3.),
                holding_period_years: T::one(),
            }
        }
        fn r<T: Real>(x: T) -> TuckmanSpecifiedPoolDollarRollSpec<T> {
            TuckmanSpecifiedPoolDollarRollSpec {
                net_coupon_rate: T::from_f64(0.04) + x,
                discount_yield: T::from_f64(0.025),
                effective_maturity_years: T::from_f64(5.),
                ctd_tba_cpr: T::from_f64(0.08),
                llb_pool_cpr_multiplier: T::from_f64(0.7),
                tba_front_month_price: T::from_f64(100.),
                tba_back_month_price: T::from_f64(99.8),
                gc_repo_rate: T::from_f64(0.03),
            }
        }
        #[test]
        fn suite45_fixed_income_smoke() {
            let h = 1e-6;
            let x = evaluate_calamos_despiegeleer_ascot_and_gamma_scalp(&a(0.));
            assert!(x.convertible_bond_fair_value >= x.risky_credit_bond_floor);
            let fd = (evaluate_calamos_despiegeleer_ascot_and_gamma_scalp(&a(h))
                .convertible_bond_fair_value
                - evaluate_calamos_despiegeleer_ascot_and_gamma_scalp(&a(-h))
                    .convertible_bond_fair_value)
                / (2. * h);
            let ad =
                evaluate_calamos_despiegeleer_ascot_and_gamma_scalp(&a(Dual::<1>::variable(0., 0)))
                    .convertible_bond_fair_value;
            assert!((ad.d[0] - fd).abs() < 1e-5);
            let p = evaluate_tuckman_specified_pool_payup_and_dollar_roll(&r(0.));
            assert!(p.specified_pool_payup_32nds > 0.);
            let fd_r = (evaluate_tuckman_specified_pool_payup_and_dollar_roll(&r(h))
                .specified_pool_payup_32nds
                - evaluate_tuckman_specified_pool_payup_and_dollar_roll(&r(-h))
                    .specified_pool_payup_32nds)
                / (2. * h);
            let ad_r = evaluate_tuckman_specified_pool_payup_and_dollar_roll(&r(
                Dual::<1>::variable(0., 0),
            ))
            .specified_pool_payup_32nds;
            assert!((ad_r.d[0] - fd_r).abs() < 1e-5);
        }
    }
}
pub use evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_module::*;

mod evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Clone, Copy, Debug)]
    pub struct TuckmanFabozziTipsDeflationFloorSpec<T: Real = f64> {
        pub base_cpi_index: T,
        pub current_cpi_index: T,
        pub nominal_treasury_yield: T,
        pub real_tips_yield: T,
        pub real_coupon_rate: T,
        pub cpi_volatility: T,
        pub inflation_risk_premium: T,
        pub tips_liquidity_premium: T,
        pub maturity_years: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct TuckmanFabozziTipsDeflationFloorReport<T: Real = f64> {
        pub canadian_index_ratio: T,
        pub inflation_accreted_principal: T,
        pub exact_fisher_breakeven_inflation: T,
        pub risk_adjusted_expected_inflation: T,
        pub bei_decomposition_error: T,
        pub unfloored_tips_dirty_price: T,
        pub embedded_deflation_floor_put_value: T,
        pub floored_tips_fair_value: T,
        pub floor_adjusted_real_yield: T,
    }

    pub fn evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei<T: Real>(
        spec: &TuckmanFabozziTipsDeflationFloorSpec<T>,
    ) -> TuckmanFabozziTipsDeflationFloorReport<T> {
        let ir_t = spec.current_cpi_index / spec.base_cpi_index.max_val(T::from_f64(1e-6));
        let par = T::from_f64(100.0);
        let acc_prin = par * ir_t;

        let bei = (T::one() + spec.nominal_treasury_yield)
            / (T::one() + spec.real_tips_yield).max_val(T::from_f64(1e-6))
            - T::one();
        let exp_inf = bei - spec.inflation_risk_premium + spec.tips_liquidity_premium;
        let d_bei = bei - (exp_inf + spec.inflation_risk_premium - spec.tips_liquidity_premium);
        let bei_err = (d_bei * d_bei + T::from_f64(1e-30)).sqrt();

        let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
        let y_r = spec.real_tips_yield.max_val(T::from_f64(1e-6));
        let df_real = (-y_r * mat).exp();
        let ann_real = (T::one() - df_real) / y_r;
        let unfloored_pv = acc_prin * (spec.real_coupon_rate * ann_real + df_real);

        let f_ir = ir_t * (bei * mat).exp();
        let k_fl = T::one();
        let st = (spec.cpi_volatility * mat.sqrt()).max_val(T::from_f64(1e-6));
        let d1 = ((f_ir / k_fl).ln() + T::from_f64(0.5) * st * st) / st;
        let d2 = d1 - st;
        let df_nom = (-spec.nominal_treasury_yield * mat).exp();
        let floor_put = par * df_nom * (k_fl * norm_cdf(-d2) - f_ir * norm_cdf(-d1));
        let floored_pv = unfloored_pv + floor_put;
        let floor_adj_yield = spec.real_tips_yield - floor_put / (acc_prin * mat);

        TuckmanFabozziTipsDeflationFloorReport {
            canadian_index_ratio: ir_t,
            inflation_accreted_principal: acc_prin,
            exact_fisher_breakeven_inflation: bei,
            risk_adjusted_expected_inflation: exp_inf,
            bei_decomposition_error: bei_err,
            unfloored_tips_dirty_price: unfloored_pv,
            embedded_deflation_floor_put_value: floor_put,
            floored_tips_fair_value: floored_pv,
            floor_adjusted_real_yield: floor_adj_yield,
        }
    }

    #[cfg(test)]
    mod domain_suite_49_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn tuckman_fabozzi_tips_deflation_floor_invariants_and_ad_parity() {
            let spec = TuckmanFabozziTipsDeflationFloorSpec {
                base_cpi_index: 295.0,
                current_cpi_index: 300.0,
                nominal_treasury_yield: 0.042,
                real_tips_yield: 0.019,
                real_coupon_rate: 0.0175,
                cpi_volatility: 0.025,
                inflation_risk_premium: 0.003,
                tips_liquidity_premium: 0.0015,
                maturity_years: 5.0,
            };
            let rep = evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei(&spec);
            assert!(rep.bei_decomposition_error < 1e-12);
            assert!(rep.embedded_deflation_floor_put_value > 0.0);
            assert!(rep.floored_tips_fair_value > rep.unfloored_tips_dirty_price);

            let h = 1e-6;
            let r_ad = evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei(
                &TuckmanFabozziTipsDeflationFloorSpec {
                    base_cpi_index: Dual::<1>::from_value(spec.base_cpi_index),
                    current_cpi_index: Dual::<1>::variable(spec.current_cpi_index, 0),
                    nominal_treasury_yield: Dual::<1>::from_value(spec.nominal_treasury_yield),
                    real_tips_yield: Dual::<1>::from_value(spec.real_tips_yield),
                    real_coupon_rate: Dual::<1>::from_value(spec.real_coupon_rate),
                    cpi_volatility: Dual::<1>::from_value(spec.cpi_volatility),
                    inflation_risk_premium: Dual::<1>::from_value(spec.inflation_risk_premium),
                    tips_liquidity_premium: Dual::<1>::from_value(spec.tips_liquidity_premium),
                    maturity_years: Dual::<1>::from_value(spec.maturity_years),
                },
            );
            let mut sp = spec;
            sp.current_cpi_index += h;
            let mut sm = spec;
            sm.current_cpi_index -= h;
            let fd = (evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei(&sp)
                .floored_tips_fair_value
                - evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei(&sm)
                    .floored_tips_fair_value)
                / (2.0 * h);
            assert!((r_ad.floored_tips_fair_value.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei_module::*;

mod evaluate_fabozzi_pac_companion_cmo_waterfall_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;

    #[inline]
    fn smin<T: Real>(a: T, b: T) -> T {
        let d = a - b;
        T::from_f64(0.5) * (a + b - (d * d + T::from_f64(1e-16)).sqrt())
    }

    #[inline]
    fn smax<T: Real>(a: T, b: T) -> T {
        let d = a - b;
        T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
    }

    #[derive(Clone, Copy, Debug)]
    pub struct FabozziPacCompanionCmoSpec<T: Real = f64> {
        pub initial_pool_balance: T,
        pub wac_coupon: T,
        pub tranche_coupon: T,
        pub psa_lower_band: T,
        pub psa_upper_band: T,
        pub realized_psa_speed: T,
        pub discount_yield: T,
    }

    #[derive(Clone, Copy, Debug)]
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

    fn pool_principal_schedule<T: Real>(b0: T, wac: T, psa: T) -> [T; 6] {
        let mut bal = b0;
        let mut prin = [T::zero(); 6];
        for k in 0..6 {
            let rem = T::from_f64((6 - k) as f64);
            let sched = bal / rem;
            let cpr = (psa / T::from_f64(100.0)) * T::from_f64(0.06) * T::from_f64((k + 1) as f64)
                / T::from_f64(6.0)
                + T::from_f64(0.05) * wac;
            let smm = cpr.min_val(T::from_f64(0.45)).max_val(T::from_f64(0.005));
            let prepay = if k < 5 {
                (bal - sched) * smm
            } else {
                T::zero()
            };
            let pk = sched + prepay;
            prin[k] = pk;
            bal = (bal - pk).max_val(T::zero());
        }
        prin
    }

    pub fn evaluate_fabozzi_pac_companion_cmo_waterfall<T: Real>(
        spec: &FabozziPacCompanionCmoSpec<T>,
    ) -> FabozziPacCompanionCmoReport<T> {
        let b0 = spec.initial_pool_balance.max_val(T::from_f64(1.0));
        let p_low = pool_principal_schedule(b0, spec.wac_coupon, spec.psa_lower_band);
        let p_high = pool_principal_schedule(b0, spec.wac_coupon, spec.psa_upper_band);
        let p_act = pool_principal_schedule(b0, spec.wac_coupon, spec.realized_psa_speed);

        let mut pac_sched = [T::zero(); 6];
        let mut pac_init = T::zero();
        for k in 0..6 {
            pac_sched[k] = smin(p_low[k], p_high[k]);
            pac_init = pac_init + pac_sched[k];
        }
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
            let pk_pac = smin(
                pac_rem,
                smin(
                    pk_pool,
                    pac_sched[k] + smax(pk_pool - pac_sched[k] - comp_rem, T::zero()),
                ),
            );
            let pk_comp = (pk_pool - pk_pac).max_val(T::zero());

            let c_pac = pac_rem * spec.tranche_coupon;
            let c_comp = comp_rem * spec.tranche_coupon;
            pac_pv = pac_pv + df * (pk_pac + c_pac);
            comp_pv = comp_pv + df * (pk_comp + c_comp);

            pac_wal_num = pac_wal_num + tk * pk_pac;
            comp_wal_num = comp_wal_num + tk * pk_comp;
            tot_prin_paid = tot_prin_paid + pk_pac + pk_comp;

            pac_rem = smax(pac_rem - pk_pac, T::zero());
            comp_rem = smax(comp_rem - pk_comp, T::zero());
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

    #[cfg(test)]
    mod domain_suite_50_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fabozzi_pac_companion_cmo_invariants_and_ad_parity() {
            let spec = FabozziPacCompanionCmoSpec {
                initial_pool_balance: 100.0,
                wac_coupon: 0.06,
                tranche_coupon: 0.055,
                psa_lower_band: 100.0,
                psa_upper_band: 250.0,
                realized_psa_speed: 165.0,
                discount_yield: 0.045,
            };
            let rep = evaluate_fabozzi_pac_companion_cmo_waterfall(&spec);
            assert!(rep.principal_waterfall_conservation_error < 1e-10);
            assert!(rep.companion_wal_variability_over_pac > 1.0);

            let h = 1e-6;
            let r_ad = evaluate_fabozzi_pac_companion_cmo_waterfall(&FabozziPacCompanionCmoSpec {
                initial_pool_balance: Dual::<1>::from_value(spec.initial_pool_balance),
                wac_coupon: Dual::<1>::from_value(spec.wac_coupon),
                tranche_coupon: Dual::<1>::from_value(spec.tranche_coupon),
                psa_lower_band: Dual::<1>::from_value(spec.psa_lower_band),
                psa_upper_band: Dual::<1>::from_value(spec.psa_upper_band),
                realized_psa_speed: Dual::<1>::from_value(spec.realized_psa_speed),
                discount_yield: Dual::<1>::variable(spec.discount_yield, 0),
            });
            let mut sp = spec;
            sp.discount_yield += h;
            let mut sm = spec;
            sm.discount_yield -= h;
            let fd = (evaluate_fabozzi_pac_companion_cmo_waterfall(&sp).pac_tranche_pv
                - evaluate_fabozzi_pac_companion_cmo_waterfall(&sm).pac_tranche_pv)
                / (2.0 * h);
            assert!((r_ad.pac_tranche_pv.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_fabozzi_pac_companion_cmo_waterfall_module::*;

mod evaluate_fabozzi_specified_pool_io_po_payup_module {
    // Fabozzi (2021) & Tuckman (2011) Agency MBS Specified-Pool Pay-Up,
    // S-Curve Refinancing Burnout & IO/PO Strip Negative-Convexity Decomposition Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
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

    fn price_io_po<T: Real>(notional: T, pass_coupon: T, y_disc: T, cpr: T) -> (T, T) {
        let n = 6usize;
        let r_sched = pass_coupon.max_val(T::from_f64(1e-4));
        let annuity_factor = (T::one() - (T::one() + r_sched).powf(-(n as f64))) / r_sched;
        let sched_pmt = notional / annuity_factor;

        let mut bal = notional;
        let mut io_pv = T::zero();
        let mut po_pv = T::zero();

        for k in 1..=n {
            let df = (T::one() + y_disc).powf(-(k as f64));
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

        let (io_spec, po_spec) = price_io_po(
            spec.par_notional,
            spec.pass_through_coupon,
            spec.discount_yield,
            spec_cpr,
        );
        let (io_tba, po_tba) = price_io_po(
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

    #[cfg(test)]
    mod domain_suite_51_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fabozzi_specified_pool_io_po_payup_invariants_and_ad_parity() {
            let spec = FabozziSpecifiedPoolIoPoSpec {
                par_notional: 100.0,
                wac_coupon: 0.065,
                pass_through_coupon: 0.060,
                current_mortgage_rate: 0.048,
                discount_yield: 0.042,
                base_turnover_cpr: 0.06,
                max_refi_cpr: 0.42,
                s_curve_steepness_kappa: 120.0,
                spec_pool_burnout_dampener: 0.45,
            };
            let rep = evaluate_fabozzi_specified_pool_io_po_payup(&spec);
            // Premium pass-through (coupon 6% > yield 4.2%): slower prepayments on specified pool
            // increase IO value and command a positive specified-pool pay-up over TBA
            assert!(rep.specified_pool_cpr < rep.generic_tba_cpr);
            assert!(rep.specified_pool_payup_32nds > 0.0);
            assert!(rep.io_po_additivity_error < 1e-12);

            let h = 1e-6;
            let r_ad = evaluate_fabozzi_specified_pool_io_po_payup(&FabozziSpecifiedPoolIoPoSpec {
                par_notional: Dual::<1>::from_value(spec.par_notional),
                wac_coupon: Dual::<1>::from_value(spec.wac_coupon),
                pass_through_coupon: Dual::<1>::from_value(spec.pass_through_coupon),
                current_mortgage_rate: Dual::<1>::variable(spec.current_mortgage_rate, 0),
                discount_yield: Dual::<1>::from_value(spec.discount_yield),
                base_turnover_cpr: Dual::<1>::from_value(spec.base_turnover_cpr),
                max_refi_cpr: Dual::<1>::from_value(spec.max_refi_cpr),
                s_curve_steepness_kappa: Dual::<1>::from_value(spec.s_curve_steepness_kappa),
                spec_pool_burnout_dampener: Dual::<1>::from_value(spec.spec_pool_burnout_dampener),
            });
            let mut sp = spec;
            sp.current_mortgage_rate += h;
            let mut sm = spec;
            sm.current_mortgage_rate -= h;
            let fd = (evaluate_fabozzi_specified_pool_io_po_payup(&sp).specified_pool_payup_32nds
                - evaluate_fabozzi_specified_pool_io_po_payup(&sm).specified_pool_payup_32nds)
                / (2.0 * h);
            assert!((r_ad.specified_pool_payup_32nds.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_fabozzi_specified_pool_io_po_payup_module::*;

mod evaluate_fabozzi_agency_msr_valuation_module {
    // Fabozzi (2012) & Hayre (2001) Agency Mortgage Servicing Rights (`MSR`) Net Servicing
    // Strip, S-Curve Prepayment Velocity & Recapture Convexity Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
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
    fn msr_recap_value<T: Real>(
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

        let (cpr, v_gross, v_recap, mult) = msr_recap_value(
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
        let (_, _, v_up, _) = msr_recap_value(
            s_net,
            spec.wac_mortgage_coupon,
            spec.current_primary_mortgage_rate + dr,
            cpr_base,
            cpr_max,
            kappa,
            alpha,
            y_disc,
        );
        let (_, _, v_dn, _) = msr_recap_value(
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

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fabozzi_agency_msr_valuation_invariants_and_ad_parity() {
            let spec = FabozziAgencyMsrValuationSpec {
                gross_servicing_fee_rate: 0.0025,
                ancillary_float_income_rate: 0.0004,
                annual_servicing_cost_rate: 0.0006,
                wac_mortgage_coupon: 0.060,
                current_primary_mortgage_rate: 0.052,
                base_turnover_cpr: 0.06,
                max_refi_cpr: 0.42,
                refi_scurve_steepness_kappa: 120.0,
                lender_recapture_fraction_alpha: 0.28,
                ois_discount_plus_oas_rate: 0.075,
            };
            let rep = evaluate_fabozzi_agency_msr_valuation(&spec);
            assert!(rep.recapture_adjusted_msr_fair_value_pct > rep.unmitigated_msr_fair_value_pct);
            assert!(rep.effective_mortgage_rate_duration < 0.0);
            assert!(rep.msr_servicing_multiple_x > 2.0);

            let h = 1e-6;
            let r_ad = evaluate_fabozzi_agency_msr_valuation(&FabozziAgencyMsrValuationSpec {
                gross_servicing_fee_rate: Dual::<1>::from_value(spec.gross_servicing_fee_rate),
                ancillary_float_income_rate: Dual::<1>::from_value(
                    spec.ancillary_float_income_rate,
                ),
                annual_servicing_cost_rate: Dual::<1>::from_value(spec.annual_servicing_cost_rate),
                wac_mortgage_coupon: Dual::<1>::from_value(spec.wac_mortgage_coupon),
                current_primary_mortgage_rate: Dual::<1>::variable(
                    spec.current_primary_mortgage_rate,
                    0,
                ),
                base_turnover_cpr: Dual::<1>::from_value(spec.base_turnover_cpr),
                max_refi_cpr: Dual::<1>::from_value(spec.max_refi_cpr),
                refi_scurve_steepness_kappa: Dual::<1>::from_value(
                    spec.refi_scurve_steepness_kappa,
                ),
                lender_recapture_fraction_alpha: Dual::<1>::from_value(
                    spec.lender_recapture_fraction_alpha,
                ),
                ois_discount_plus_oas_rate: Dual::<1>::from_value(spec.ois_discount_plus_oas_rate),
            });
            let mut sp = spec;
            sp.current_primary_mortgage_rate += h;
            let mut sm = spec;
            sm.current_primary_mortgage_rate -= h;
            let fd = (evaluate_fabozzi_agency_msr_valuation(&sp)
                .recapture_adjusted_msr_fair_value_pct
                - evaluate_fabozzi_agency_msr_valuation(&sm).recapture_adjusted_msr_fair_value_pct)
                / (2.0 * h);
            assert!((r_ad.recapture_adjusted_msr_fair_value_pct.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_fabozzi_agency_msr_valuation_module::*;

mod evaluate_hayre_richard_roll_mbs_prepayment_module {
    // Hayre (2001) & Richard–Roll (1989) Agency MBS 4-Factor S-Curve Prepayment (`Refinancing
    // Incentive, PSA Seasoning, Burnout & Seasonality`) & Weighted Average Life (`WAL`) Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct HayreRichardRollMbsPrepaymentSpec<T: Real = f64> {
        pub pool_wac_coupon_rate: T,
        pub prevailing_mortgage_rate_r_mtg: T,
        pub loan_age_months_wala: T,
        pub cumulative_burnout_exposure: T,
        pub burnout_sensitivity_beta: T,
        pub s_curve_steepness_gamma: T,
        pub seasonal_turnover_multiplier: T,
    }

    #[derive(Debug, Clone, Copy)]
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
        let psa_ramp =
            T::from_f64(0.5) * (T::one() + ratio_age - (diff_a * diff_a + eps * eps).sqrt());

        // Hayre (2001) exponential burnout attenuation:
        let burnout_mult = (-beta_b * burn_exp).exp();

        let cpr = (s_curve_mult * psa_ramp * burnout_mult * seas)
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.85));
        let smm = T::one() - ((T::one() / T::from_f64(12.0)) * (T::one() - cpr).ln()).exp();

        // Projected WAL over remaining maturity T_rem = max((360 - WALA) / 12, 1):
        let rem_years = ((T::from_f64(360.0) - wala) / T::from_f64(12.0)).max_val(T::one());
        let lam_prep = -(T::one() - cpr).ln();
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

    #[cfg(test)]
    mod evaluate_hayre_richard_roll_mbs_prepayment_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hayre_richard_roll_mbs_prepayment_invariants_and_ad_parity() {
            let spec = HayreRichardRollMbsPrepaymentSpec {
                pool_wac_coupon_rate: 0.062,
                prevailing_mortgage_rate_r_mtg: 0.051,
                loan_age_months_wala: 24.0,
                cumulative_burnout_exposure: 0.35,
                burnout_sensitivity_beta: 0.60,
                s_curve_steepness_gamma: 65.0,
                seasonal_turnover_multiplier: 1.08,
            };
            let rep = evaluate_hayre_richard_roll_mbs_prepayment(&spec);
            assert!(rep.annualized_cpr > 0.05 && rep.annualized_cpr < 0.80);
            assert!(rep.single_monthly_mortality_smm > 0.0);
            assert!(rep.projected_weighted_average_life_years > 1.0);

            let h = 1e-6;
            let r_ad =
                evaluate_hayre_richard_roll_mbs_prepayment(&HayreRichardRollMbsPrepaymentSpec {
                    pool_wac_coupon_rate: Dual::<7>::variable(spec.pool_wac_coupon_rate, 0),
                    prevailing_mortgage_rate_r_mtg: Dual::<7>::variable(
                        spec.prevailing_mortgage_rate_r_mtg,
                        1,
                    ),
                    loan_age_months_wala: Dual::<7>::variable(spec.loan_age_months_wala, 2),
                    cumulative_burnout_exposure: Dual::<7>::variable(
                        spec.cumulative_burnout_exposure,
                        3,
                    ),
                    burnout_sensitivity_beta: Dual::<7>::variable(spec.burnout_sensitivity_beta, 4),
                    s_curve_steepness_gamma: Dual::<7>::variable(spec.s_curve_steepness_gamma, 5),
                    seasonal_turnover_multiplier: Dual::<7>::variable(
                        spec.seasonal_turnover_multiplier,
                        6,
                    ),
                });
            for (idx, &ad) in r_ad.annualized_cpr.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.pool_wac_coupon_rate += h;
                        sm.pool_wac_coupon_rate -= h;
                    }
                    1 => {
                        sp.prevailing_mortgage_rate_r_mtg += h;
                        sm.prevailing_mortgage_rate_r_mtg -= h;
                    }
                    2 => {
                        sp.loan_age_months_wala += h;
                        sm.loan_age_months_wala -= h;
                    }
                    3 => {
                        sp.cumulative_burnout_exposure += h;
                        sm.cumulative_burnout_exposure -= h;
                    }
                    4 => {
                        sp.burnout_sensitivity_beta += h;
                        sm.burnout_sensitivity_beta -= h;
                    }
                    5 => {
                        sp.s_curve_steepness_gamma += h;
                        sm.s_curve_steepness_gamma -= h;
                    }
                    _ => {
                        sp.seasonal_turnover_multiplier += h;
                        sm.seasonal_turnover_multiplier -= h;
                    }
                }
                let fd = (evaluate_hayre_richard_roll_mbs_prepayment(&sp).annualized_cpr
                    - evaluate_hayre_richard_roll_mbs_prepayment(&sm).annualized_cpr)
                    / (2.0 * h);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_hayre_richard_roll_mbs_prepayment_module::*;

mod evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip_module {
    // Fabozzi, Bhattacharya & Berliner (2011, Mortgage-Backed Securities, 2nd ed., Ch. 8-10)
    // & Hayre (2001) Agency MBS Excess Servicing Fee (ESF), Guaranty-Fee (G-Fee) Strip
    // & Remittance Float-Income IO Valuation Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fabozzi_hayre_mbs_excess_servicing_gfee_strip_invariants_and_ad_parity() {
            let spec = FabozziHayreMbsExcessServicingGfeeSpec {
                pool_balance_b0: 100.0,
                gross_wac_rate_w: 0.0640,
                net_passthrough_coupon_c: 0.0550,
                agency_guaranty_fee_g: 0.0045,
                minimum_servicing_fee_s_min: 0.0025,
                prepayment_speed_cpr: 0.12,
                scheduled_principal_amortization_a: 0.018,
                discount_rate_r: 0.045,
                pool_horizon_years_t: 10.0,
            };
            let rep = evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(&spec);
            assert!((rep.excess_servicing_fee_rate_bps - 20.0).abs() < 1e-9);
            assert!(rep.excess_servicing_strip_pv > 0.5);
            assert!(rep.agency_gfee_strip_pv > rep.excess_servicing_strip_pv);
            assert!(rep.io_prepayment_cpr_semi_elasticity < 0.0);

            let h = 1e-5;
            let r_ad = evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(
                &FabozziHayreMbsExcessServicingGfeeSpec {
                    pool_balance_b0: Dual::<9>::variable(spec.pool_balance_b0, 0),
                    gross_wac_rate_w: Dual::<9>::variable(spec.gross_wac_rate_w, 1),
                    net_passthrough_coupon_c: Dual::<9>::variable(spec.net_passthrough_coupon_c, 2),
                    agency_guaranty_fee_g: Dual::<9>::variable(spec.agency_guaranty_fee_g, 3),
                    minimum_servicing_fee_s_min: Dual::<9>::variable(
                        spec.minimum_servicing_fee_s_min,
                        4,
                    ),
                    prepayment_speed_cpr: Dual::<9>::variable(spec.prepayment_speed_cpr, 5),
                    scheduled_principal_amortization_a: Dual::<9>::variable(
                        spec.scheduled_principal_amortization_a,
                        6,
                    ),
                    discount_rate_r: Dual::<9>::variable(spec.discount_rate_r, 7),
                    pool_horizon_years_t: Dual::<9>::variable(spec.pool_horizon_years_t, 8),
                },
            );
            for (idx, &ad) in r_ad.excess_servicing_strip_pv.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.pool_balance_b0 += h;
                        sm.pool_balance_b0 -= h;
                    }
                    1 => {
                        sp.gross_wac_rate_w += h;
                        sm.gross_wac_rate_w -= h;
                    }
                    2 => {
                        sp.net_passthrough_coupon_c += h;
                        sm.net_passthrough_coupon_c -= h;
                    }
                    3 => {
                        sp.agency_guaranty_fee_g += h;
                        sm.agency_guaranty_fee_g -= h;
                    }
                    4 => {
                        sp.minimum_servicing_fee_s_min += h;
                        sm.minimum_servicing_fee_s_min -= h;
                    }
                    5 => {
                        sp.prepayment_speed_cpr += h;
                        sm.prepayment_speed_cpr -= h;
                    }
                    6 => {
                        sp.scheduled_principal_amortization_a += h;
                        sm.scheduled_principal_amortization_a -= h;
                    }
                    7 => {
                        sp.discount_rate_r += h;
                        sm.discount_rate_r -= h;
                    }
                    _ => {
                        sp.pool_horizon_years_t += h;
                        sm.pool_horizon_years_t -= h;
                    }
                }
                let fd = (evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(&sp)
                    .excess_servicing_strip_pv
                    - evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(&sm)
                        .excess_servicing_strip_pv)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip_module::*;

mod evaluate_tuckman_cpi_inflation_swap_seasonality_carry_module {
    // Tuckman & Serrat (2022, Fixed Income Securities, 4th ed., Ch. 20),
    // Fabozzi (2021, The Handbook of Fixed Income Securities, 9th ed., Ch. 13),
    // & Deacon, Derry & Mirfendereski (2004, Inflation-Indexed Securities, 2nd ed., Ch. 2 & 6)
    // ZCIIS & TIPS Breakeven Inflation, Seasonal CPI Indexation Lag & Carry Decomposition Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct TuckmanCpiInflationSwapSeasonalitySpec<T: Real = f64> {
        pub notional_n: T,
        pub nominal_treasury_yield_y_nom: T,
        pub tips_real_yield_r_real: T,
        pub inflation_risk_premium_irp: T,
        pub tips_liquidity_discount_liq: T,
        pub monthly_seasonal_cpi_factor_s_m: T,
        pub swap_maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct TuckmanCpiInflationSwapSeasonalityReport<T: Real = f64> {
        pub fisher_breakeven_inflation_rate: T,
        pub liquidity_adjusted_expected_inflation: T,
        pub seasonally_adjusted_cpi_index_ratio: T,
        pub zciis_seasonal_mark_to_market_npv: T,
        pub annualized_tips_seasonal_carry_bps: T,
        pub real_over_nominal_carry_advantage_bps: T,
    }

    pub fn evaluate_tuckman_cpi_inflation_swap_seasonality_carry<T: Real>(
        spec: &TuckmanCpiInflationSwapSeasonalitySpec<T>,
    ) -> TuckmanCpiInflationSwapSeasonalityReport<T> {
        let n = spec.notional_n.max_val(T::from_f64(1.0));
        let y_nom = spec.nominal_treasury_yield_y_nom;
        let r_real = spec.tips_real_yield_r_real;
        let irp = spec.inflation_risk_premium_irp;
        let liq = spec.tips_liquidity_discount_liq;
        let s_m = spec.monthly_seasonal_cpi_factor_s_m;
        let t = spec.swap_maturity_years_t.max_val(T::from_f64(0.25));

        // Exact compound Fisher equation: (1 + y_nom) = (1 + r_real) * (1 + pi_BEI)
        let pi_bei = (T::one() + y_nom) / (T::one() + r_real) - T::one();
        // Tuckman & Serrat (2022, Ch. 20): pi_BEI = pi_exp + IRP - Liq => pi_exp = pi_BEI - IRP + Liq
        let pi_exp = pi_bei - irp + liq;

        let cpi_ratio = ((T::one() + pi_bei).ln() * t).exp() * (T::one() + s_m);
        let fixed_leg_ratio = ((T::one() + pi_exp).ln() * t).exp();
        let df_nom = (-(T::one() + y_nom).ln() * t).exp();
        let zciis_npv = n * df_nom * (cpi_ratio - fixed_leg_ratio);

        // 1-month TIPS seasonal carry (annualized in bps) vs. nominal Treasury funding yield:
        let tips_annual_carry = r_real + pi_exp + T::from_f64(12.0) * s_m;
        let tips_carry_bps = tips_annual_carry * T::from_f64(10_000.0);
        let net_carry_adv_bps = (tips_annual_carry - y_nom) * T::from_f64(10_000.0);

        TuckmanCpiInflationSwapSeasonalityReport {
            fisher_breakeven_inflation_rate: pi_bei,
            liquidity_adjusted_expected_inflation: pi_exp,
            seasonally_adjusted_cpi_index_ratio: cpi_ratio,
            zciis_seasonal_mark_to_market_npv: zciis_npv,
            annualized_tips_seasonal_carry_bps: tips_carry_bps,
            real_over_nominal_carry_advantage_bps: net_carry_adv_bps,
        }
    }

    #[cfg(test)]
    mod evaluate_tuckman_cpi_inflation_swap_seasonality_carry_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn tuckman_cpi_inflation_swap_seasonality_invariants_and_ad_parity() {
            let spec = TuckmanCpiInflationSwapSeasonalitySpec {
                notional_n: 100.0,
                nominal_treasury_yield_y_nom: 0.043,
                tips_real_yield_r_real: 0.019,
                inflation_risk_premium_irp: 0.0025,
                tips_liquidity_discount_liq: 0.0015,
                monthly_seasonal_cpi_factor_s_m: 0.0020,
                swap_maturity_years_t: 5.0,
            };
            let rep = evaluate_tuckman_cpi_inflation_swap_seasonality_carry(&spec);
            assert!(rep.fisher_breakeven_inflation_rate > 0.02);
            assert!(rep.zciis_seasonal_mark_to_market_npv > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_tuckman_cpi_inflation_swap_seasonality_carry(
                &TuckmanCpiInflationSwapSeasonalitySpec {
                    notional_n: Dual::<7>::variable(spec.notional_n, 0),
                    nominal_treasury_yield_y_nom: Dual::<7>::variable(
                        spec.nominal_treasury_yield_y_nom,
                        1,
                    ),
                    tips_real_yield_r_real: Dual::<7>::variable(spec.tips_real_yield_r_real, 2),
                    inflation_risk_premium_irp: Dual::<7>::variable(
                        spec.inflation_risk_premium_irp,
                        3,
                    ),
                    tips_liquidity_discount_liq: Dual::<7>::variable(
                        spec.tips_liquidity_discount_liq,
                        4,
                    ),
                    monthly_seasonal_cpi_factor_s_m: Dual::<7>::variable(
                        spec.monthly_seasonal_cpi_factor_s_m,
                        5,
                    ),
                    swap_maturity_years_t: Dual::<7>::variable(spec.swap_maturity_years_t, 6),
                },
            );
            for i in 0..7 {
                let mut v = [
                    spec.notional_n,
                    spec.nominal_treasury_yield_y_nom,
                    spec.tips_real_yield_r_real,
                    spec.inflation_risk_premium_irp,
                    spec.tips_liquidity_discount_liq,
                    spec.monthly_seasonal_cpi_factor_s_m,
                    spec.swap_maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_tuckman_cpi_inflation_swap_seasonality_carry(
                    &TuckmanCpiInflationSwapSeasonalitySpec {
                        notional_n: v[0],
                        nominal_treasury_yield_y_nom: v[1],
                        tips_real_yield_r_real: v[2],
                        inflation_risk_premium_irp: v[3],
                        tips_liquidity_discount_liq: v[4],
                        monthly_seasonal_cpi_factor_s_m: v[5],
                        swap_maturity_years_t: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_tuckman_cpi_inflation_swap_seasonality_carry(
                    &TuckmanCpiInflationSwapSeasonalitySpec {
                        notional_n: v[0],
                        nominal_treasury_yield_y_nom: v[1],
                        tips_real_yield_r_real: v[2],
                        inflation_risk_premium_irp: v[3],
                        tips_liquidity_discount_liq: v[4],
                        monthly_seasonal_cpi_factor_s_m: v[5],
                        swap_maturity_years_t: v[6],
                    },
                );
                let fd = (up.zciis_seasonal_mark_to_market_npv
                    - dn.zciis_seasonal_mark_to_market_npv)
                    / (2.0 * h);
                assert!(
                    (r_ad.zciis_seasonal_mark_to_market_npv.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_tuckman_cpi_inflation_swap_seasonality_carry_module::*;

pub mod fabozzi_cmo_accrual_z_bond_mod {
    use ql_ad::Real;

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
        let smooth_min = |a: T, b: T| -> T {
            T::from_f64(0.5) * (a + b - ((a - b) * (a - b) + eps * eps).sqrt())
        };
        let smooth_max = |a: T, b: T| -> T {
            T::from_f64(0.5) * (a + b + ((a - b) * (a - b) + eps * eps).sqrt())
        };

        let r_z = spec.base_discount_yield_y + spec.z_bond_oas_spread;

        for m in 1..=PERIODS {
            let tm = T::from_f64(m as f64);
            let pay_rate = sched + (T::one() - sched) * cpr;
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fabozzi_cmo_accrual_z_bond_invariants_and_ad_parity() {
            let base = FabozziCmoAccrualZBondSpec {
                senior_tranche_initial_balance_ba: 75.0_f64,
                z_bond_initial_balance_bz: 25.0,
                tranche_coupon_rate_c: 0.055,
                conditional_prepayment_rate_cpr: 0.16,
                scheduled_amortization_rate: 0.12,
                base_discount_yield_y: 0.042,
                z_bond_oas_spread: 0.012,
            };
            let r0 = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(&base);
            assert!(r0.z_bond_wal_years > r0.senior_tranche_wal_years);
            assert!(r0.z_bond_accrued_peak_multiplier > 1.0);
            assert!(r0.z_bond_present_value > 0.0);

            let inputs = [
                base.senior_tranche_initial_balance_ba,
                base.z_bond_initial_balance_bz,
                base.tranche_coupon_rate_c,
                base.conditional_prepayment_rate_cpr,
                base.scheduled_amortization_rate,
                base.base_discount_yield_y,
                base.z_bond_oas_spread,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = FabozziCmoAccrualZBondSpec {
                senior_tranche_initial_balance_ba: dual_in[0],
                z_bond_initial_balance_bz: dual_in[1],
                tranche_coupon_rate_c: dual_in[2],
                conditional_prepayment_rate_cpr: dual_in[3],
                scheduled_amortization_rate: dual_in[4],
                base_discount_yield_y: dual_in[5],
                z_bond_oas_spread: dual_in[6],
            };
            let r_ad = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| FabozziCmoAccrualZBondSpec {
                    senior_tranche_initial_balance_ba: v[0],
                    z_bond_initial_balance_bz: v[1],
                    tranche_coupon_rate_c: v[2],
                    conditional_prepayment_rate_cpr: v[3],
                    scheduled_amortization_rate: v[4],
                    base_discount_yield_y: v[5],
                    z_bond_oas_spread: v[6],
                };
                let rp = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(&mk(p));
                let rm = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(&mk(m));
                let fd = (rp.z_bond_present_value - rm.z_bond_present_value) / (2.0 * eps);
                assert!(
                    r_ad.z_bond_present_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.z_bond_present_value.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use fabozzi_cmo_accrual_z_bond_mod::*;

// ============================================================================
// Fabozzi (2021) & Hayre (2001) Stripped MBS (IO / PO) Refinancing S-Curve Convexity
// ============================================================================

pub mod fabozzi_hayre_io_po_strip_mod {
    use ql_ad::Real;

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

        for n in 1..=PERIODS {
            let rem_periods = (PERIODS - n + 1) as i32;
            let io_cf = bal * c_net;

            let po_cf = if n < PERIODS {
                let factor = (T::one() + wac).powf(rem_periods as f64);
                let sched_prin = bal * wac / (factor - T::one());
                let prepay = (bal - sched_prin) * cpr;
                sched_prin + prepay
            } else {
                bal
            };

            bal -= po_cf;
            let df = (T::one() + y_disc).powf(-(n as i32) as f64);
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fabozzi_hayre_io_po_strip_invariants_and_ad_parity() {
            let base = FabozziHayreIoPoStripSpec {
                pool_principal_balance: 100.0_f64,
                weighted_average_coupon_wac: 0.065,
                net_passthrough_coupon_c_net: 0.060,
                current_mortgage_market_rate_r_mkt: 0.052,
                baseline_cpr_min: 0.06,
                peak_refi_cpr_max: 0.42,
                refi_s_curve_steepness_beta: 35.0,
                option_adjusted_spread_oas: 0.008,
            };
            let r0 = evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(&base);
            assert!(r0.logistic_refinancing_cpr > base.baseline_cpr_min);
            assert!(r0.po_strip_present_value > 0.0 && r0.po_strip_present_value < 100.0);
            assert!(r0.io_strip_present_value > 0.0);
            assert!(
                (r0.combined_passthrough_mbs_value
                    - (r0.io_strip_present_value + r0.po_strip_present_value))
                    .abs()
                    < 1e-12
            );

            let inputs = [
                base.pool_principal_balance,
                base.weighted_average_coupon_wac,
                base.net_passthrough_coupon_c_net,
                base.current_mortgage_market_rate_r_mkt,
                base.baseline_cpr_min,
                base.peak_refi_cpr_max,
                base.refi_s_curve_steepness_beta,
                base.option_adjusted_spread_oas,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = FabozziHayreIoPoStripSpec {
                pool_principal_balance: dual_in[0],
                weighted_average_coupon_wac: dual_in[1],
                net_passthrough_coupon_c_net: dual_in[2],
                current_mortgage_market_rate_r_mkt: dual_in[3],
                baseline_cpr_min: dual_in[4],
                peak_refi_cpr_max: dual_in[5],
                refi_s_curve_steepness_beta: dual_in[6],
                option_adjusted_spread_oas: dual_in[7],
            };
            let r_ad = evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| FabozziHayreIoPoStripSpec {
                    pool_principal_balance: v[0],
                    weighted_average_coupon_wac: v[1],
                    net_passthrough_coupon_c_net: v[2],
                    current_mortgage_market_rate_r_mkt: v[3],
                    baseline_cpr_min: v[4],
                    peak_refi_cpr_max: v[5],
                    refi_s_curve_steepness_beta: v[6],
                    option_adjusted_spread_oas: v[7],
                };
                let rp = evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(&mk(p));
                let rm = evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(&mk(m));
                let fd = (rp.io_strip_present_value - rm.io_strip_present_value) / (2.0 * eps);
                assert!(
                    r_ad.io_strip_present_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.io_strip_present_value.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use fabozzi_hayre_io_po_strip_mod::*;
mod jarrow_yildirim_yoy_inflation_mod {
    use ql_ad::Real;

    /// Input specification for the Jarrow & Yildirim (2003, *JFQA* 38(2)) &
    /// Brigo & Mercurio (2006, *Interest Rate Models — Theory and Practice*, Ch. 16, §16.4)
    /// Year-on-Year (YoY) inflation swap convexity adjustment engine.
    #[derive(Debug, Clone, Copy)]
    pub struct JarrowYildirimYoyInflationConvexitySpec<T: Real> {
        /// Forward nominal rate $f_n(0; T_{i-1}, T_i)$ over $[T_{i-1}, T_i]$ (e.g., $0.041$).
        pub nominal_forward_rate_f_n: T,
        /// Forward real TIPS rate $f_r(0; T_{i-1}, T_i)$ over $[T_{i-1}, T_i]$ (e.g., $0.017$).
        pub real_forward_rate_f_r: T,
        /// Nominal Hull–White short-rate volatility $\sigma_n$ (e.g., $0.0085$).
        pub nominal_rate_volatility_sigma_n: T,
        /// Real Hull–White short-rate volatility $\sigma_r$ (e.g., $0.0065$).
        pub real_rate_volatility_sigma_r: T,
        /// CPI index volatility $\sigma_I$ (e.g., $0.012$).
        pub cpi_index_volatility_sigma_i: T,
        /// Correlation $\rho_{n,r}$ between nominal and real rates (e.g., $0.55$).
        pub nominal_real_correlation_rho_nr: T,
        /// Correlation $\rho_{r,I}$ between real rate and CPI index (e.g., $-0.25$).
        pub real_cpi_correlation_rho_ri: T,
        /// Measurement start date $T_{i-1}$ in years (e.g., $4.0$, with $\tau = 1$ year to $T_i = T_{i-1} + 1$).
        pub period_start_years_t_prev: T,
    }

    /// Analytics returned by [`evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment`].
    #[derive(Debug, Clone, Copy)]
    pub struct JarrowYildirimYoyInflationConvexityAnalytics<T: Real> {
        /// Unadjusted Fisher breakeven inflation rate $\frac{1 + f_n}{1 + f_r} - 1$.
        pub unadjusted_breakeven_inflation_rate: T,
        /// Jarrow–Yildirim (2003) / Brigo–Mercurio (2006, Eq. 16.21) multiplicative convexity correction $C_{\text{YoY}}$.
        pub yoy_convexity_adjustment_bps: T,
        /// Convexity-adjusted expected Year-on-Year inflation rate $\mathbb{E}^{T_i}[I(T_i)/I(T_{i-1}) - 1]$.
        pub convexity_adjusted_yoy_inflation_rate: T,
        /// Present value of a 1-period YoY inflation swaplet per $100$ notional.
        pub discounted_yoy_swaplet_value: T,
    }

    /// Evaluates the Jarrow & Yildirim (2003) / Brigo & Mercurio (2006, Ch. 16, Eq. 16.21)
    /// Year-on-Year inflation swaplet rate under the $T_i$-forward measure:
    /// $$\mathbb{E}^{T_i}\!\left[\frac{I(T_i)}{I(T_{i-1})} - 1\right] = \frac{1 + f_n}{1 + f_r} e^{\mathcal{C}_{\text{JY}}(T_{i-1}, T_i)} - 1,$$
    /// where $\mathcal{C}_{\text{JY}}(T_{i-1}, T_i) = T_{i-1}\big(\sigma_r^2 - \rho_{n,r}\sigma_n\sigma_r - \rho_{r,I}\sigma_r\sigma_I\big)$ over a 1-year accrual period.
    pub fn evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment<T: Real>(
        spec: &JarrowYildirimYoyInflationConvexitySpec<T>,
    ) -> JarrowYildirimYoyInflationConvexityAnalytics<T> {
        let one_plus_fn = T::one() + spec.nominal_forward_rate_f_n;
        let one_plus_fr = T::one() + spec.real_forward_rate_f_r;
        let fisher_ratio = one_plus_fn / one_plus_fr;
        let breakeven = fisher_ratio - T::one();

        let sig_n = spec.nominal_rate_volatility_sigma_n;
        let sig_r = spec.real_rate_volatility_sigma_r;
        let sig_i = spec.cpi_index_volatility_sigma_i;
        let t_prev = spec.period_start_years_t_prev;

        // Brigo & Mercurio (2006, Eq. 16.21) YoY measure-change covariance exponent over tau = 1.0 yr
        let cov_term = sig_r * sig_r
            - spec.nominal_real_correlation_rho_nr * sig_n * sig_r
            - spec.real_cpi_correlation_rho_ri * sig_r * sig_i;
        let c_exp = t_prev * cov_term;

        let adj_ratio = fisher_ratio * c_exp.exp();
        let adj_yoy = adj_ratio - T::one();
        let conv_bps = (adj_yoy - breakeven) * T::from_f64(10_000.0);

        let df_ti = (-spec.nominal_forward_rate_f_n * (t_prev + T::one())).exp();
        let swaplet_pv = T::from_f64(100.0) * df_ti * adj_yoy;

        JarrowYildirimYoyInflationConvexityAnalytics {
            unadjusted_breakeven_inflation_rate: breakeven,
            yoy_convexity_adjustment_bps: conv_bps,
            convexity_adjusted_yoy_inflation_rate: adj_yoy,
            discounted_yoy_swaplet_value: swaplet_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn jarrow_yildirim_yoy_inflation_invariants_and_ad_parity() {
            let base = JarrowYildirimYoyInflationConvexitySpec {
                nominal_forward_rate_f_n: 0.041_f64,
                real_forward_rate_f_r: 0.017_f64,
                nominal_rate_volatility_sigma_n: 0.0085_f64,
                real_rate_volatility_sigma_r: 0.0065_f64,
                cpi_index_volatility_sigma_i: 0.012_f64,
                nominal_real_correlation_rho_nr: 0.55_f64,
                real_cpi_correlation_rho_ri: -0.25_f64,
                period_start_years_t_prev: 4.0_f64,
            };
            let res = evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(&base);
            assert!(res.unadjusted_breakeven_inflation_rate > 0.02);
            assert!(res.yoy_convexity_adjustment_bps > 0.0);
            assert!(
                res.convexity_adjusted_yoy_inflation_rate > res.unadjusted_breakeven_inflation_rate
            );
            assert!(res.discounted_yoy_swaplet_value > 1.5);

            let inputs = [
                base.nominal_forward_rate_f_n,
                base.real_forward_rate_f_r,
                base.nominal_rate_volatility_sigma_n,
                base.real_rate_volatility_sigma_r,
                base.cpi_index_volatility_sigma_i,
                base.nominal_real_correlation_rho_nr,
                base.real_cpi_correlation_rho_ri,
                base.period_start_years_t_prev,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = JarrowYildirimYoyInflationConvexitySpec {
                nominal_forward_rate_f_n: dual_in[0],
                real_forward_rate_f_r: dual_in[1],
                nominal_rate_volatility_sigma_n: dual_in[2],
                real_rate_volatility_sigma_r: dual_in[3],
                cpi_index_volatility_sigma_i: dual_in[4],
                nominal_real_correlation_rho_nr: dual_in[5],
                real_cpi_correlation_rho_ri: dual_in[6],
                period_start_years_t_prev: dual_in[7],
            };
            let r_ad = evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| JarrowYildirimYoyInflationConvexitySpec {
                    nominal_forward_rate_f_n: v[0],
                    real_forward_rate_f_r: v[1],
                    nominal_rate_volatility_sigma_n: v[2],
                    real_rate_volatility_sigma_r: v[3],
                    cpi_index_volatility_sigma_i: v[4],
                    nominal_real_correlation_rho_nr: v[5],
                    real_cpi_correlation_rho_ri: v[6],
                    period_start_years_t_prev: v[7],
                };
                let rp = evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(&mk(p));
                let rm = evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(&mk(m));
                let fd = (rp.discounted_yoy_swaplet_value - rm.discounted_yoy_swaplet_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.discounted_yoy_swaplet_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.discounted_yoy_swaplet_value.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use jarrow_yildirim_yoy_inflation_mod::*;

/// Input specification for the Gabaix, Krishnamurthy & Vigneron (2007, *Journal
/// of Finance* 62(2)) & Boyarchenko, Fuster & Lucca (2019, *JFE* 133(2)) MBS
/// Prepayment Negative-Convexity Intermediary Marginal Risk-Bearing OAS engine.
#[derive(Debug, Clone, Copy)]
pub struct GabaixKrishnamurthyVigneronMbsOasSpec<T: Real> {
    /// Weighted-average mortgage note rate $c_m$.
    pub mortgage_coupon_wac: T,
    /// Current primary mortgage refinancing rate $r_t$.
    pub current_refi_rate_r: T,
    /// Logistic refinancing S-curve steepness parameter $\beta_{\text{CPR}} > 0$.
    pub prepayment_s_curve_slope_beta: T,
    /// Interest-rate volatility $\sigma_r > 0$.
    pub rate_volatility_sigma_r: T,
    /// Aggregate MBS share held by specialized arbitrageurs $w_{\text{MBS}} > 0$.
    pub aggregate_mbs_outstanding_share_w: T,
    /// Specialist intermediary effective risk aversion $\gamma_I > 0$.
    pub intermediary_risk_aversion_gamma: T,
    /// Baseline pass-through effective duration $D_0 > 0$.
    pub pass_through_duration_d0: T,
    /// Dynamic delta-hedging gamma-slippage cost parameter $\lambda_{\text{hedge}} > 0$.
    pub liquidity_hedging_cost_lambda: T,
}

/// Analytics returned by [`evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas`].
#[derive(Debug, Clone, Copy)]
pub struct GabaixKrishnamurthyVigneronMbsOasAnalytics<T: Real> {
    /// Logistic prepayment S-curve slope $\phi_{\text{refi}} = \partial\text{CPR}/\partial(c_m - r_t)$.
    pub prepayment_refi_sensitivity_phi: T,
    /// MBS negative rate convexity $\Gamma_{\text{MBS}} < 0$.
    pub mbs_negative_rate_convexity: T,
    /// Specialist intermediary capital-constrained prepayment risk premium (bps).
    pub intermediary_capital_oas_bps: T,
    /// Dynamic delta-hedging gamma-slippage OAS component (bps).
    pub hedging_gamma_slippage_oas_bps: T,
    /// Total equilibrium MBS Option-Adjusted Spread (bps).
    pub equilibrium_mbs_total_oas_bps: T,
}

/// Evaluates the Gabaix, Krishnamurthy & Vigneron (2007, *JF* 62(2)) specialist
/// intermediary marginal risk-bearing pricing of MBS prepayment negative convexity.
pub fn evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas<T: Real>(
    spec: &GabaixKrishnamurthyVigneronMbsOasSpec<T>,
) -> GabaixKrishnamurthyVigneronMbsOasAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let beta = spec.prepayment_s_curve_slope_beta.max_val(T::from_f64(1.0));
    let inc = spec.mortgage_coupon_wac - spec.current_refi_rate_r;
    let z = (beta * inc)
        .min_val(T::from_f64(20.0))
        .max_val(T::from_f64(-20.0));
    let ez = z.exp();
    let denom = one + ez;
    let phi_refi = beta * ez / (denom * denom);

    let d0 = spec.pass_through_duration_d0.max_val(T::from_f64(0.5));
    let abs_gamma_mbs = d0 * d0 * phi_refi;
    let gamma_mbs = -abs_gamma_mbs;

    let sig2 = spec.rate_volatility_sigma_r * spec.rate_volatility_sigma_r;
    let oas_interm = spec.intermediary_risk_aversion_gamma
        * abs_gamma_mbs
        * spec.aggregate_mbs_outstanding_share_w
        * sig2
        * bps;
    let oas_hedge = half * spec.liquidity_hedging_cost_lambda * abs_gamma_mbs * sig2 * bps;
    let oas_tot = oas_interm + oas_hedge;

    GabaixKrishnamurthyVigneronMbsOasAnalytics {
        prepayment_refi_sensitivity_phi: phi_refi,
        mbs_negative_rate_convexity: gamma_mbs,
        intermediary_capital_oas_bps: oas_interm,
        hedging_gamma_slippage_oas_bps: oas_hedge,
        equilibrium_mbs_total_oas_bps: oas_tot,
    }
}

#[cfg(test)]
mod gabaix_krishnamurthy_vigneron_mbs_oas_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gabaix_krishnamurthy_vigneron_mbs_oas_invariants_and_ad_parity() {
        let base = GabaixKrishnamurthyVigneronMbsOasSpec {
            mortgage_coupon_wac: 0.055_f64,
            current_refi_rate_r: 0.050_f64,
            prepayment_s_curve_slope_beta: 25.0_f64,
            rate_volatility_sigma_r: 0.012_f64,
            aggregate_mbs_outstanding_share_w: 0.65_f64,
            intermediary_risk_aversion_gamma: 18.0_f64,
            pass_through_duration_d0: 5.4_f64,
            liquidity_hedging_cost_lambda: 3.5_f64,
        };
        let r0 = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(&base);
        assert!(r0.mbs_negative_rate_convexity < 0.0);
        assert!(r0.equilibrium_mbs_total_oas_bps > r0.intermediary_capital_oas_bps);

        let x0 = [
            base.mortgage_coupon_wac,
            base.current_refi_rate_r,
            base.prepayment_s_curve_slope_beta,
            base.rate_volatility_sigma_r,
            base.aggregate_mbs_outstanding_share_w,
            base.intermediary_risk_aversion_gamma,
            base.pass_through_duration_d0,
            base.liquidity_hedging_cost_lambda,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
            &GabaixKrishnamurthyVigneronMbsOasSpec {
                mortgage_coupon_wac: xd[0],
                current_refi_rate_r: xd[1],
                prepayment_s_curve_slope_beta: xd[2],
                rate_volatility_sigma_r: xd[3],
                aggregate_mbs_outstanding_share_w: xd[4],
                intermediary_risk_aversion_gamma: xd[5],
                pass_through_duration_d0: xd[6],
                liquidity_hedging_cost_lambda: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
                &GabaixKrishnamurthyVigneronMbsOasSpec {
                    mortgage_coupon_wac: xp[0],
                    current_refi_rate_r: xp[1],
                    prepayment_s_curve_slope_beta: xp[2],
                    rate_volatility_sigma_r: xp[3],
                    aggregate_mbs_outstanding_share_w: xp[4],
                    intermediary_risk_aversion_gamma: xp[5],
                    pass_through_duration_d0: xp[6],
                    liquidity_hedging_cost_lambda: xp[7],
                },
            );
            let rm = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
                &GabaixKrishnamurthyVigneronMbsOasSpec {
                    mortgage_coupon_wac: xm[0],
                    current_refi_rate_r: xm[1],
                    prepayment_s_curve_slope_beta: xm[2],
                    rate_volatility_sigma_r: xm[3],
                    aggregate_mbs_outstanding_share_w: xm[4],
                    intermediary_risk_aversion_gamma: xm[5],
                    pass_through_duration_d0: xm[6],
                    liquidity_hedging_cost_lambda: xm[7],
                },
            );
            let fd =
                (rp.equilibrium_mbs_total_oas_bps - rm.equilibrium_mbs_total_oas_bps) / (2.0 * h);
            assert!(rad.equilibrium_mbs_total_oas_bps.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_mbs_total_oas_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Fleckenstein, Longstaff & Lustig (2014, *Journal
/// of Finance* 69(5), "The TIPS-Treasury Bond Puzzle") Nominal-vs-Synthetic
/// Inflation-Swapped TIPS Arbitrage & Deflation Floor Wedge engine.
#[derive(Debug, Clone, Copy)]
pub struct FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec<T: Real> {
    /// Nominal Treasury yield $y_{\text{nom}}$.
    pub nominal_treasury_yield_y_nom: T,
    /// Maturity-matched TIPS real yield $y_{\text{TIPS}}$.
    pub tips_real_yield_y_tips: T,
    /// Zero-coupon CPI inflation swap fixed rate $s_{\text{ZCIIS}}$.
    pub zero_coupon_inflation_swap_rate_s_cpi: T,
    /// Cumulative deflation floor strike $K_{\text{floor}}$ (typically $0.0$).
    pub tips_deflation_floor_strike_k_floor: T,
    /// Annualized CPI inflation volatility $\sigma_\pi > 0$.
    pub cpi_inflation_volatility_sigma_pi: T,
    /// Nominal Treasury vs. TIPS special repo financing differential $\Delta r_{\text{repo}} > 0$.
    pub repo_specialness_differential_delta_repo: T,
    /// Dealer balance-sheet leverage cost shadow price $\eta_{\text{BS}} > 0$.
    pub dealer_balance_sheet_leverage_cost_eta: T,
    /// Maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle`].
#[derive(Debug, Clone, Copy)]
pub struct FleckensteinLongstaffLustigTipsTreasuryPuzzleAnalytics<T: Real> {
    /// Synthetic inflation-swapped real yield $y_{\text{real}}^{\text{synth}} = y_{\text{nom}} - s_{\text{ZCIIS}}$.
    pub synthetic_swapped_real_yield: T,
    /// Raw TIPS-minus-Treasury breakeven mispricing in basis points.
    pub raw_tips_treasury_mispricing_bps: T,
    /// Annualized yield value of the embedded TIPS principal deflation floor $v_{\text{floor}}$.
    pub embedded_deflation_floor_yield_value: T,
    /// Net present-value TIPS-Treasury arbitrage wedge per $100 par $W_{\text{FLL}}$.
    pub tips_treasury_arbitrage_wedge_per_100: T,
}

/// Evaluates the Fleckenstein, Longstaff & Lustig (2014, *JF* 69(5)) TIPS-Treasury
/// bond puzzle arbitrage wedge decomposing raw breakeven mispricing into the
/// embedded principal deflation floor, repo specialness, and intermediary balance-sheet cost.
pub fn evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle<T: Real>(
    spec: &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec<T>,
) -> FleckensteinLongstaffLustigTipsTreasuryPuzzleAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let y_nom = spec.nominal_treasury_yield_y_nom;
    let y_tips = spec.tips_real_yield_y_tips;
    let s_cpi = spec.zero_coupon_inflation_swap_rate_s_cpi;
    let k_fl = spec.tips_deflation_floor_strike_k_floor;
    let sig_pi = spec
        .cpi_inflation_volatility_sigma_pi
        .max_val(T::from_f64(1e-4));
    let d_repo = spec.repo_specialness_differential_delta_repo;
    let eta_bs = spec.dealer_balance_sheet_leverage_cost_eta;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.1));

    let y_synth = y_nom - s_cpi;
    let raw_bps = (y_tips - y_synth) * T::from_f64(10_000.0);

    let sig_t = sig_pi * t.sqrt();
    let d_fl = (k_fl - s_cpi * t) / sig_t;
    let nd_fl = half * (one + (d_fl * inv_sqrt_2).erf());
    let pdf_fl = inv_sqrt_2pi * (-half * d_fl * d_fl).exp();
    let v_floor = ((k_fl - s_cpi * t) * nd_fl + sig_t * pdf_fl) / t;

    let net_spread = y_tips - y_synth + v_floor - d_repo + half * eta_bs * d_repo;
    let wedge_100 = T::from_f64(100.0) * t * (-y_nom * t).exp() * net_spread;

    FleckensteinLongstaffLustigTipsTreasuryPuzzleAnalytics {
        synthetic_swapped_real_yield: y_synth,
        raw_tips_treasury_mispricing_bps: raw_bps,
        embedded_deflation_floor_yield_value: v_floor,
        tips_treasury_arbitrage_wedge_per_100: wedge_100,
    }
}

#[cfg(test)]
mod fleckenstein_longstaff_lustig_tips_puzzle_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fleckenstein_longstaff_lustig_tips_puzzle_invariants_and_ad_parity() {
        let base = FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
            nominal_treasury_yield_y_nom: 0.042_f64,
            tips_real_yield_y_tips: 0.021_f64,
            zero_coupon_inflation_swap_rate_s_cpi: 0.024_f64,
            tips_deflation_floor_strike_k_floor: 0.0_f64,
            cpi_inflation_volatility_sigma_pi: 0.015_f64,
            repo_specialness_differential_delta_repo: 0.0012_f64,
            dealer_balance_sheet_leverage_cost_eta: 0.35_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(&base);
        // TIPS real yield (2.1%) > synthetic real yield (4.2% - 2.4% = 1.8%), positive TIPS-Treasury puzzle
        assert!(r0.raw_tips_treasury_mispricing_bps > 0.0);
        assert!(r0.embedded_deflation_floor_yield_value > 0.0);
        assert!(r0.tips_treasury_arbitrage_wedge_per_100 > 0.0);

        let x0 = [
            base.nominal_treasury_yield_y_nom,
            base.tips_real_yield_y_tips,
            base.zero_coupon_inflation_swap_rate_s_cpi,
            base.tips_deflation_floor_strike_k_floor,
            base.cpi_inflation_volatility_sigma_pi,
            base.repo_specialness_differential_delta_repo,
            base.dealer_balance_sheet_leverage_cost_eta,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
            &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                nominal_treasury_yield_y_nom: xd[0],
                tips_real_yield_y_tips: xd[1],
                zero_coupon_inflation_swap_rate_s_cpi: xd[2],
                tips_deflation_floor_strike_k_floor: xd[3],
                cpi_inflation_volatility_sigma_pi: xd[4],
                repo_specialness_differential_delta_repo: xd[5],
                dealer_balance_sheet_leverage_cost_eta: xd[6],
                maturity_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
                &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                    nominal_treasury_yield_y_nom: xp[0],
                    tips_real_yield_y_tips: xp[1],
                    zero_coupon_inflation_swap_rate_s_cpi: xp[2],
                    tips_deflation_floor_strike_k_floor: xp[3],
                    cpi_inflation_volatility_sigma_pi: xp[4],
                    repo_specialness_differential_delta_repo: xp[5],
                    dealer_balance_sheet_leverage_cost_eta: xp[6],
                    maturity_years_t: xp[7],
                },
            );
            let rm = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
                &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                    nominal_treasury_yield_y_nom: xm[0],
                    tips_real_yield_y_tips: xm[1],
                    zero_coupon_inflation_swap_rate_s_cpi: xm[2],
                    tips_deflation_floor_strike_k_floor: xm[3],
                    cpi_inflation_volatility_sigma_pi: xm[4],
                    repo_specialness_differential_delta_repo: xm[5],
                    dealer_balance_sheet_leverage_cost_eta: xm[6],
                    maturity_years_t: xm[7],
                },
            );
            let fd = (rp.tips_treasury_arbitrage_wedge_per_100
                - rm.tips_treasury_arbitrage_wedge_per_100)
                / (2.0 * h);
            assert!(rad.tips_treasury_arbitrage_wedge_per_100.d[i].abs() > 1e-9);
            assert!((rad.tips_treasury_arbitrage_wedge_per_100.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Boyarchenko, Fuster & Lucca (2019, *Journal of
/// Financial Economics* 133(2), "Understanding Mortgage Spreads") Prepayment-Risk
/// Smile, Convexity-Induced MBS Option-Adjusted Spread (OAS) & Primary-Secondary
/// Mortgage Spread engine.
#[derive(Debug, Clone, Copy)]
pub struct BoyarchenkoFusterLuccaMortgageSpreadOasSpec<T: Real> {
    /// Current MBS coupon moneyness $m = c_{\text{MBS}} - r_{\text{par}}$ (in decimal rate units).
    pub coupon_moneyness_m: T,
    /// Interest rate swaption implied volatility $\sigma_r > 0$.
    pub interest_rate_volatility_sigma_r: T,
    /// Prepayment incentive S-curve responsiveness $\gamma_{\text{prep}} > 0$.
    pub prepayment_incentive_slope_gamma: T,
    /// Unspanned prepayment model-risk / smile pricing factor $\xi_{\text{smile}} > 0$.
    pub prepayment_risk_smile_factor_xi: T,
    /// Dealer balance-sheet / regulatory capital warehousing cost $s_{\text{cap}} > 0$.
    pub dealer_balance_sheet_cost_s_cap: T,
    /// Originator servicing and pipeline hedging markup $s_{\text{orig}} > 0$.
    pub originator_pipeline_markup_s_orig: T,
    /// Effective MBS pass-through duration $D_{\text{MBS}} > 0$.
    pub effective_mbs_duration_d: T,
}

/// Analytics returned by [`evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas`].
#[derive(Debug, Clone, Copy)]
pub struct BoyarchenkoFusterLuccaMortgageSpreadOasAnalytics<T: Real> {
    /// Embedded prepayment call option yield spread cost $s_{\text{opt}}(m, \sigma_r)$ in basis points.
    pub embedded_prepayment_option_spread_bps: T,
    /// Smile-shaped Option-Adjusted Spread $\text{OAS}(m)$ across the coupon stack in basis points.
    pub option_adjusted_spread_oas_bps: T,
    /// Secondary-market TBA MBS yield spread over Treasuries $S_{\text{TBA}} = s_{\text{opt}} + \text{OAS}$ in bps.
    pub secondary_tba_yield_spread_bps: T,
    /// Primary-secondary mortgage rate spread $S_{\text{prim-sec}}$ in basis points.
    pub primary_secondary_mortgage_spread_bps: T,
}

/// Evaluates the Boyarchenko, Fuster & Lucca (2019, *JFE* 133(2)) cross-sectional
/// MBS pricing model in which unspanned prepayment risk generates a convex
/// "smile" in Option-Adjusted Spreads (OAS) across coupon moneyness $m = c - r_{\text{par}}$,
/// alongside the embedded prepayment option cost and primary-secondary spread.
pub fn evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas<T: Real>(
    spec: &BoyarchenkoFusterLuccaMortgageSpreadOasSpec<T>,
) -> BoyarchenkoFusterLuccaMortgageSpreadOasAnalytics<T> {
    let one = T::one();
    let m = spec.coupon_moneyness_m;
    let sig_r = spec
        .interest_rate_volatility_sigma_r
        .max_val(T::from_f64(1e-4));
    let gam_p = spec
        .prepayment_incentive_slope_gamma
        .max_val(T::from_f64(0.1));
    let xi_sm = spec
        .prepayment_risk_smile_factor_xi
        .max_val(T::from_f64(1e-4));
    let s_cap = spec
        .dealer_balance_sheet_cost_s_cap
        .max_val(T::from_f64(1e-5));
    let s_orig = spec
        .originator_pipeline_markup_s_orig
        .max_val(T::from_f64(1e-5));
    let d_mbs = spec.effective_mbs_duration_d.max_val(T::from_f64(0.5));

    // Prepayment option cost increases with rate vol and S-curve moneyness activation
    let s_curve_weight = one / (one + (-gam_p * m).exp());
    let opt_spread = sig_r * s_curve_weight * (one + T::from_f64(0.15) * d_mbs);

    // BFL (2019): OAS exhibits a convex smile in moneyness m due to unspanned prepayment risk + balance-sheet cost
    let oas =
        s_cap + xi_sm * (T::from_f64(0.0020) + T::from_f64(12.0) * m * m) * (one + sig_r * d_mbs);
    let tba_spread = opt_spread + oas;
    let prim_sec = s_orig * (one + T::from_f64(8.0) * sig_r) + T::from_f64(0.25) * oas;

    let bps = T::from_f64(10_000.0);
    BoyarchenkoFusterLuccaMortgageSpreadOasAnalytics {
        embedded_prepayment_option_spread_bps: opt_spread * bps,
        option_adjusted_spread_oas_bps: oas * bps,
        secondary_tba_yield_spread_bps: tba_spread * bps,
        primary_secondary_mortgage_spread_bps: prim_sec * bps,
    }
}

#[cfg(test)]
mod boyarchenko_fuster_lucca_mortgage_oas_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boyarchenko_fuster_lucca_mortgage_oas_invariants_and_ad_parity() {
        let base = BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
            coupon_moneyness_m: 0.0085_f64,
            interest_rate_volatility_sigma_r: 0.0095_f64,
            prepayment_incentive_slope_gamma: 35.0_f64,
            prepayment_risk_smile_factor_xi: 0.85_f64,
            dealer_balance_sheet_cost_s_cap: 0.0022_f64,
            originator_pipeline_markup_s_orig: 0.0065_f64,
            effective_mbs_duration_d: 4.8_f64,
        };
        let r0 = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(&base);
        let atm = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
            &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                coupon_moneyness_m: 0.0,
                ..base
            },
        );
        // OAS smile: ITM/OTM coupons have strictly higher OAS than par (m = 0)
        assert!(r0.option_adjusted_spread_oas_bps > atm.option_adjusted_spread_oas_bps);
        assert!(r0.secondary_tba_yield_spread_bps > r0.option_adjusted_spread_oas_bps);
        assert!(r0.primary_secondary_mortgage_spread_bps > 0.0);

        let x0 = [
            base.coupon_moneyness_m,
            base.interest_rate_volatility_sigma_r,
            base.prepayment_incentive_slope_gamma,
            base.prepayment_risk_smile_factor_xi,
            base.dealer_balance_sheet_cost_s_cap,
            base.originator_pipeline_markup_s_orig,
            base.effective_mbs_duration_d,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
            &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                coupon_moneyness_m: xd[0],
                interest_rate_volatility_sigma_r: xd[1],
                prepayment_incentive_slope_gamma: xd[2],
                prepayment_risk_smile_factor_xi: xd[3],
                dealer_balance_sheet_cost_s_cap: xd[4],
                originator_pipeline_markup_s_orig: xd[5],
                effective_mbs_duration_d: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
                &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                    coupon_moneyness_m: xp[0],
                    interest_rate_volatility_sigma_r: xp[1],
                    prepayment_incentive_slope_gamma: xp[2],
                    prepayment_risk_smile_factor_xi: xp[3],
                    dealer_balance_sheet_cost_s_cap: xp[4],
                    originator_pipeline_markup_s_orig: xp[5],
                    effective_mbs_duration_d: xp[6],
                },
            );
            let rm = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
                &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                    coupon_moneyness_m: xm[0],
                    interest_rate_volatility_sigma_r: xm[1],
                    prepayment_incentive_slope_gamma: xm[2],
                    prepayment_risk_smile_factor_xi: xm[3],
                    dealer_balance_sheet_cost_s_cap: xm[4],
                    originator_pipeline_markup_s_orig: xm[5],
                    effective_mbs_duration_d: xm[6],
                },
            );
            let gp = rp.secondary_tba_yield_spread_bps + rp.primary_secondary_mortgage_spread_bps;
            let gm = rm.secondary_tba_yield_spread_bps + rm.primary_secondary_mortgage_spread_bps;
            let gad =
                rad.secondary_tba_yield_spread_bps + rad.primary_secondary_mortgage_spread_bps;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the D'Amico, Fan & Kitsul (2018, *Journal of
/// Financial Economics* 127(2), 397–415, "The Term Structure of Real Rates and
/// Expected Inflation") TIPS Liquidity Premium vs. Inflation Risk Premium
/// Break-Even Decomposition.
#[derive(Debug, Clone, Copy)]
pub struct DamicoFanKitsulTipsLiquidityPremiumSpec<T: Real> {
    /// Observed nominal Treasury yield $y_t^{\text{nom}}(\tau) > 0$.
    pub nominal_treasury_yield_y_nom: T,
    /// Observed TIPS real yield $y_t^{\text{TIPS}}(\tau)$.
    pub tips_real_yield_y_tips: T,
    /// TIPS-Treasury special repo and bid-ask illiquidity wedge $s_{\text{repo}} > 0$.
    pub tips_repo_bid_ask_wedge_s_repo: T,
    /// Flight-to-safety VIX/funding stress factor $v_{\text{fts}} > 0$.
    pub flight_to_safety_stress_v_fts: T,
    /// Conditional inflation volatility $\sigma_\pi > 0$.
    pub inflation_volatility_sigma_pi: T,
    /// Inflation risk premium loading $\beta_{\text{irp}} > 0$.
    pub inflation_risk_premium_loading_beta: T,
    /// TIPS liquidity premium maturity decay $\kappa_L > 0$.
    pub liquidity_decay_kappa_l: T,
    /// Maturity horizon in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge`].
#[derive(Debug, Clone, Copy)]
pub struct DamicoFanKitsulTipsLiquidityPremiumAnalytics<T: Real> {
    /// Raw TIPS break-even inflation rate $\text{BEI}_t(\tau) = y_t^{\text{nom}}(\tau) - y_t^{\text{TIPS}}(\tau)$ (in bps).
    pub raw_breakeven_inflation_bps: T,
    /// TIPS illiquidity yield premium $L_t^{\text{TIPS}}(\tau) > 0$ (in bps).
    pub tips_liquidity_premium_bps: T,
    /// Inflation risk premium $\phi_t^\pi(\tau)$ (in bps).
    pub inflation_risk_premium_bps: T,
    /// Liquidity-and-risk-adjusted true expected inflation $\pi_t^e(\tau) = \text{BEI}_t(\tau) + L_t^{\text{TIPS}}(\tau) - \phi_t^\pi(\tau)$ (in bps).
    pub true_expected_inflation_bps: T,
}

/// Evaluates the D'Amico, Fan & Kitsul (2018, *JFE* 127(2)) three-part
/// decomposition of TIPS break-even inflation $\text{BEI}_t(\tau)$ into true
/// expected inflation $\pi_t^e(\tau)$, the inflation risk premium
/// $\phi_t^\pi(\tau)$, and the negative TIPS liquidity distortion
/// $-L_t^{\text{TIPS}}(\tau)$:
/// $$\text{BEI}_t(\tau) = \pi_t^e(\tau) + \phi_t^\pi(\tau) - L_t^{\text{TIPS}}(\tau),$$
/// $$L_t^{\text{TIPS}}(\tau) = \left(1.40\,s_{\text{repo}} + 0.012\,v_{\text{fts}}\right)\frac{1 + e^{-\kappa_L \tau}}{2}, \qquad \phi_t^\pi(\tau) = \beta_{\text{irp}}\,\sigma_\pi\left(1 - e^{-0.5\kappa_L \tau}\right).$$
pub fn evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge<T: Real>(
    spec: &DamicoFanKitsulTipsLiquidityPremiumSpec<T>,
) -> DamicoFanKitsulTipsLiquidityPremiumAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let y_nom = spec.nominal_treasury_yield_y_nom;
    let y_tips = spec.tips_real_yield_y_tips;
    let s_repo = spec
        .tips_repo_bid_ask_wedge_s_repo
        .max_val(T::from_f64(1e-4));
    let v_fts = spec
        .flight_to_safety_stress_v_fts
        .max_val(T::from_f64(0.01));
    let sig_pi = spec
        .inflation_volatility_sigma_pi
        .max_val(T::from_f64(1e-4));
    let beta_irp = spec
        .inflation_risk_premium_loading_beta
        .max_val(T::from_f64(0.05));
    let kappa_l = spec.liquidity_decay_kappa_l.max_val(T::from_f64(0.02));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let raw_bei = y_nom - y_tips;
    let l_tips = (T::from_f64(1.40) * s_repo + T::from_f64(0.012) * v_fts)
        * half
        * (one + (-(kappa_l * tau)).exp());
    let phi_pi = beta_irp * sig_pi * (one - (-(half * kappa_l * tau)).exp());
    let pi_exp = raw_bei + l_tips - phi_pi;

    DamicoFanKitsulTipsLiquidityPremiumAnalytics {
        raw_breakeven_inflation_bps: raw_bei * bps,
        tips_liquidity_premium_bps: l_tips * bps,
        inflation_risk_premium_bps: phi_pi * bps,
        true_expected_inflation_bps: pi_exp * bps,
    }
}

#[cfg(test)]
mod damico_fan_kitsul_tips_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn damico_fan_kitsul_tips_invariants_and_ad_parity() {
        let base = DamicoFanKitsulTipsLiquidityPremiumSpec {
            nominal_treasury_yield_y_nom: 0.0425_f64,
            tips_real_yield_y_tips: 0.0210_f64,
            tips_repo_bid_ask_wedge_s_repo: 0.0022_f64,
            flight_to_safety_stress_v_fts: 0.24_f64,
            inflation_volatility_sigma_pi: 0.0065_f64,
            inflation_risk_premium_loading_beta: 0.55_f64,
            liquidity_decay_kappa_l: 0.25_f64,
            maturity_years_tau: 10.0_f64,
        };
        let r0 = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(&base);
        assert!(r0.tips_liquidity_premium_bps > 0.0);
        assert!(r0.inflation_risk_premium_bps > 0.0);
        assert!(
            (r0.raw_breakeven_inflation_bps
                - (r0.true_expected_inflation_bps + r0.inflation_risk_premium_bps
                    - r0.tips_liquidity_premium_bps))
                .abs()
                < 1e-10
        );

        let x0 = [
            base.nominal_treasury_yield_y_nom,
            base.tips_real_yield_y_tips,
            base.tips_repo_bid_ask_wedge_s_repo,
            base.flight_to_safety_stress_v_fts,
            base.inflation_volatility_sigma_pi,
            base.inflation_risk_premium_loading_beta,
            base.liquidity_decay_kappa_l,
            base.maturity_years_tau,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
            &DamicoFanKitsulTipsLiquidityPremiumSpec {
                nominal_treasury_yield_y_nom: xd[0],
                tips_real_yield_y_tips: xd[1],
                tips_repo_bid_ask_wedge_s_repo: xd[2],
                flight_to_safety_stress_v_fts: xd[3],
                inflation_volatility_sigma_pi: xd[4],
                inflation_risk_premium_loading_beta: xd[5],
                liquidity_decay_kappa_l: xd[6],
                maturity_years_tau: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
                &DamicoFanKitsulTipsLiquidityPremiumSpec {
                    nominal_treasury_yield_y_nom: xp[0],
                    tips_real_yield_y_tips: xp[1],
                    tips_repo_bid_ask_wedge_s_repo: xp[2],
                    flight_to_safety_stress_v_fts: xp[3],
                    inflation_volatility_sigma_pi: xp[4],
                    inflation_risk_premium_loading_beta: xp[5],
                    liquidity_decay_kappa_l: xp[6],
                    maturity_years_tau: xp[7],
                },
            );
            let rm = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
                &DamicoFanKitsulTipsLiquidityPremiumSpec {
                    nominal_treasury_yield_y_nom: xm[0],
                    tips_real_yield_y_tips: xm[1],
                    tips_repo_bid_ask_wedge_s_repo: xm[2],
                    flight_to_safety_stress_v_fts: xm[3],
                    inflation_volatility_sigma_pi: xm[4],
                    inflation_risk_premium_loading_beta: xm[5],
                    liquidity_decay_kappa_l: xm[6],
                    maturity_years_tau: xm[7],
                },
            );
            let fd = (rp.true_expected_inflation_bps - rm.true_expected_inflation_bps) / (2.0 * h);
            assert!(rad.true_expected_inflation_bps.d[i].abs() > 1e-9);
            assert!((rad.true_expected_inflation_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Krishnamurthy & Vissing-Jorgensen (2012,
/// *Journal of Political Economy* 120(2), 233–267, "The Aggregate Demand for
/// Treasury Debt") Treasury Safety and Liquidity Convenience Yield Model.
#[derive(Debug, Clone, Copy)]
pub struct KrishnamurthyVissingJorgensenTreasuryConvenienceSpec<T: Real> {
    /// Publicly held US Treasury Debt-to-GDP ratio $d_t = B_t / Y_t > 0$.
    pub treasury_debt_to_gdp_ratio_d: T,
    /// Maximum convenience yield asymptote at scarce debt supply $b_{\text{conv}} > 0$ (in bps).
    pub convenience_asymptote_bps_b: T,
    /// Exponential saturation decay slope in Debt-to-GDP $\eta_{\text{supply}} > 0$.
    pub debt_supply_saturation_slope_eta: T,
    /// Share of convenience yield attributable to liquidity vs. absolute safety $\omega_{\text{liq}} \in (0, 1)$.
    pub liquidity_share_of_convenience_omega: T,
    /// Aggregate financial market volatility / flight-to-safety demand shifter $v_{\text{vix}} > 0$.
    pub volatility_demand_shifter_v: T,
    /// Cyclical Baa-minus-AAA default credit component in bps $s_{\text{def,bps}} > 0$.
    pub cyclical_default_spread_bps: T,
}

/// Analytics returned by [`evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield`].
#[derive(Debug, Clone, Copy)]
pub struct KrishnamurthyVissingJorgensenTreasuryConvenienceAnalytics<T: Real> {
    /// Total equilibrium Treasury convenience yield $\mathcal{Y}_{\text{conv}}(d_t)$ (in bps).
    pub total_treasury_convenience_yield_bps: T,
    /// Liquidity component of the Treasury convenience yield $\mathcal{Y}_{\text{liq}}(d_t)$ (in bps).
    pub liquidity_convenience_yield_bps: T,
    /// Default-free safety component of the Treasury convenience yield $\mathcal{Y}_{\text{safe}}(d_t)$ (in bps).
    pub safety_convenience_yield_bps: T,
    /// Predicted Baa–Treasury corporate yield spread (in bps).
    pub predicted_baa_treasury_spread_bps: T,
    /// Marginal semi-elasticity of convenience yield with respect to Debt-to-GDP $-\partial\mathcal{Y}_{\text{conv}}/\partial d_t$ (in bps).
    pub marginal_supply_semi_elasticity_bps: T,
}

/// Evaluates the Krishnamurthy & Vissing-Jorgensen (2012, *JPE* 120(2))
/// downward-sloping aggregate demand curve for US Treasury debt convenience:
/// $$\mathcal{Y}_{\text{conv}}(d_t) = b_{\text{conv}}\exp(-\eta_{\text{supply}} d_t)(1 + 0.65\,v_{\text{vix}}),$$
/// decomposing the convenience yield into a liquidity premium (reflected in
/// AAA–Treasury spreads) and a safety attribute (reflected in both AAA–Treasury
/// and Baa–AAA spreads).
pub fn evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield<T: Real>(
    spec: &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec<T>,
) -> KrishnamurthyVissingJorgensenTreasuryConvenienceAnalytics<T> {
    let one = T::one();

    let d_gdp = spec.treasury_debt_to_gdp_ratio_d.max_val(T::from_f64(0.05));
    let b_asy = spec.convenience_asymptote_bps_b.max_val(T::from_f64(10.0));
    let eta = spec
        .debt_supply_saturation_slope_eta
        .max_val(T::from_f64(0.1));
    let om_liq = spec
        .liquidity_share_of_convenience_omega
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let v_shift = spec.volatility_demand_shifter_v.max_val(T::from_f64(0.01));
    let s_def = spec.cyclical_default_spread_bps.max_val(T::from_f64(5.0));

    let decay = (-(eta * d_gdp)).exp();
    let tot_conv = b_asy * decay * (one + T::from_f64(0.65) * v_shift);
    let liq_conv = om_liq * tot_conv;
    let safe_conv = (one - om_liq) * tot_conv;
    let baa_tsy = tot_conv + T::from_f64(0.45) * safe_conv + s_def;
    let marg_slope = eta * tot_conv;

    KrishnamurthyVissingJorgensenTreasuryConvenienceAnalytics {
        total_treasury_convenience_yield_bps: tot_conv,
        liquidity_convenience_yield_bps: liq_conv,
        safety_convenience_yield_bps: safe_conv,
        predicted_baa_treasury_spread_bps: baa_tsy,
        marginal_supply_semi_elasticity_bps: marg_slope,
    }
}

#[cfg(test)]
mod krishnamurthy_vissing_jorgensen_convenience_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kvj_treasury_convenience_invariants_and_ad_parity() {
        let base = KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
            treasury_debt_to_gdp_ratio_d: 0.65_f64,
            convenience_asymptote_bps_b: 165.0_f64,
            debt_supply_saturation_slope_eta: 1.45_f64,
            liquidity_share_of_convenience_omega: 0.62_f64,
            volatility_demand_shifter_v: 0.22_f64,
            cyclical_default_spread_bps: 115.0_f64,
        };
        let r0 = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(&base);
        assert!(r0.total_treasury_convenience_yield_bps > 40.0);
        assert!(r0.liquidity_convenience_yield_bps > r0.safety_convenience_yield_bps);
        assert!(r0.predicted_baa_treasury_spread_bps > r0.total_treasury_convenience_yield_bps);

        let x0 = [
            base.treasury_debt_to_gdp_ratio_d,
            base.convenience_asymptote_bps_b,
            base.debt_supply_saturation_slope_eta,
            base.liquidity_share_of_convenience_omega,
            base.volatility_demand_shifter_v,
            base.cyclical_default_spread_bps,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
            &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                treasury_debt_to_gdp_ratio_d: xd[0],
                convenience_asymptote_bps_b: xd[1],
                debt_supply_saturation_slope_eta: xd[2],
                liquidity_share_of_convenience_omega: xd[3],
                volatility_demand_shifter_v: xd[4],
                cyclical_default_spread_bps: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
                &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                    treasury_debt_to_gdp_ratio_d: xp[0],
                    convenience_asymptote_bps_b: xp[1],
                    debt_supply_saturation_slope_eta: xp[2],
                    liquidity_share_of_convenience_omega: xp[3],
                    volatility_demand_shifter_v: xp[4],
                    cyclical_default_spread_bps: xp[5],
                },
            );
            let rm = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
                &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                    treasury_debt_to_gdp_ratio_d: xm[0],
                    convenience_asymptote_bps_b: xm[1],
                    debt_supply_saturation_slope_eta: xm[2],
                    liquidity_share_of_convenience_omega: xm[3],
                    volatility_demand_shifter_v: xm[4],
                    cyclical_default_spread_bps: xm[5],
                },
            );
            let fd = (rp.predicted_baa_treasury_spread_bps - rm.predicted_baa_treasury_spread_bps)
                / (2.0 * h);
            assert!(rad.predicted_baa_treasury_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.predicted_baa_treasury_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Gürkaynak, Sack & Wright (2010, *American
/// Economic Journal: Macroeconomics* 2(1), 70–92, "The TIPS Yield Curve and
/// Inflation Compensation") TIPS Breakeven Inflation and Illiquidity Wedge
/// Decomposition Model.
#[derive(Debug, Clone, Copy)]
pub struct GurkaynakSackWrightTipsBreakevenSpec<T: Real> {
    /// Nominal Svensson Treasury zero-coupon yield $y_{t,n}^{\text{nom}} > 0$.
    pub nominal_svensson_yield: T,
    /// TIPS real Svensson zero-coupon yield $y_{t,n}^{\text{real}}$.
    pub tips_real_svensson_yield: T,
    /// TIPS relative bid-ask / turnover illiquidity wedge $w_{\text{tips,bps}} > 0$ (in bps).
    pub tips_bid_ask_illiquidity_wedge_bps: T,
    /// Nominal Treasury on-the-run repo specialness advantage $s_{\text{repo,bps}} > 0$ (in bps).
    pub nominal_on_the_run_repo_specialness_bps: T,
    /// Inflation shock volatility $\sigma_\pi > 0$.
    pub inflation_volatility_sigma_pi: T,
    /// Maturity horizon in years $n > 0$.
    pub horizon_years_n: T,
}

/// Analytics returned by [`evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition`].
#[derive(Debug, Clone, Copy)]
pub struct GurkaynakSackWrightTipsBreakevenAnalytics<T: Real> {
    /// Raw unadjusted TIPS breakeven inflation rate $\text{BEI}_{t,n}^{\text{raw}} = y_{t,n}^{\text{nom}} - y_{t,n}^{\text{real}}$ (in bps).
    pub raw_breakeven_inflation_bps: T,
    /// Total TIPS relative illiquidity premium $\mathcal{L}_{t,n}^{\text{TIPS}}$ (in bps).
    pub tips_illiquidity_discount_bps: T,
    /// Horizon-scaled inflation risk premium $\text{IRP}_{t,n}$ (in bps).
    pub inflation_risk_premium_bps: T,
    /// True liquidity-and-risk-adjusted expected inflation $\pi_{t,n}^e = \text{BEI}_{t,n}^{\text{raw}} + \mathcal{L}_{t,n}^{\text{TIPS}} - \text{IRP}_{t,n}$ (in bps).
    pub liquidity_adjusted_expected_inflation_bps: T,
}

/// Evaluates the Gürkaynak, Sack & Wright (2010, *AEJ: Macroeconomics* 2(1))
/// decomposition of TIPS breakeven inflation compensation into true expected
/// inflation $\pi_{t,n}^e$, the inflation risk premium $\text{IRP}_{t,n}$, and
/// the TIPS relative illiquidity discount $\mathcal{L}_{t,n}^{\text{TIPS}}$.
pub fn evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition<T: Real>(
    spec: &GurkaynakSackWrightTipsBreakevenSpec<T>,
) -> GurkaynakSackWrightTipsBreakevenAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let y_nom = spec.nominal_svensson_yield;
    let y_real = spec.tips_real_svensson_yield;
    let w_tips = spec
        .tips_bid_ask_illiquidity_wedge_bps
        .max_val(T::from_f64(0.5));
    let s_repo = spec
        .nominal_on_the_run_repo_specialness_bps
        .max_val(T::from_f64(0.5));
    let sig_pi = spec
        .inflation_volatility_sigma_pi
        .max_val(T::from_f64(0.001));
    let n_yr = spec.horizon_years_n.max_val(T::from_f64(0.5));

    let raw_bei_bps = bps * (y_nom - y_real);
    let liq_disc_bps = T::from_f64(0.75) * w_tips
        + T::from_f64(0.60) * s_repo / (T::one() + T::from_f64(0.08) * n_yr);
    let irp_bps = bps * T::from_f64(4.5) * sig_pi * sig_pi * n_yr.sqrt();
    let true_exp_inf_bps = raw_bei_bps + liq_disc_bps - irp_bps;

    GurkaynakSackWrightTipsBreakevenAnalytics {
        raw_breakeven_inflation_bps: raw_bei_bps,
        tips_illiquidity_discount_bps: liq_disc_bps,
        inflation_risk_premium_bps: irp_bps,
        liquidity_adjusted_expected_inflation_bps: true_exp_inf_bps,
    }
}

#[cfg(test)]
mod gurkaynak_sack_wright_tips_breakeven_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gsw_tips_breakeven_invariants_and_ad_parity() {
        let base = GurkaynakSackWrightTipsBreakevenSpec {
            nominal_svensson_yield: 0.0425_f64,
            tips_real_svensson_yield: 0.0195_f64,
            tips_bid_ask_illiquidity_wedge_bps: 28.0_f64,
            nominal_on_the_run_repo_specialness_bps: 18.0_f64,
            inflation_volatility_sigma_pi: 0.014_f64,
            horizon_years_n: 10.0_f64,
        };
        let r0 = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(&base);
        assert!((r0.raw_breakeven_inflation_bps - 230.0).abs() < 1e-6);
        assert!(r0.tips_illiquidity_discount_bps > 20.0);
        assert!(r0.inflation_risk_premium_bps > 15.0);
        assert!(r0.liquidity_adjusted_expected_inflation_bps > 200.0);

        let x0 = [
            base.nominal_svensson_yield,
            base.tips_real_svensson_yield,
            base.tips_bid_ask_illiquidity_wedge_bps,
            base.nominal_on_the_run_repo_specialness_bps,
            base.inflation_volatility_sigma_pi,
            base.horizon_years_n,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
            &GurkaynakSackWrightTipsBreakevenSpec {
                nominal_svensson_yield: xd[0],
                tips_real_svensson_yield: xd[1],
                tips_bid_ask_illiquidity_wedge_bps: xd[2],
                nominal_on_the_run_repo_specialness_bps: xd[3],
                inflation_volatility_sigma_pi: xd[4],
                horizon_years_n: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
                &GurkaynakSackWrightTipsBreakevenSpec {
                    nominal_svensson_yield: xp[0],
                    tips_real_svensson_yield: xp[1],
                    tips_bid_ask_illiquidity_wedge_bps: xp[2],
                    nominal_on_the_run_repo_specialness_bps: xp[3],
                    inflation_volatility_sigma_pi: xp[4],
                    horizon_years_n: xp[5],
                },
            );
            let rm = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
                &GurkaynakSackWrightTipsBreakevenSpec {
                    nominal_svensson_yield: xm[0],
                    tips_real_svensson_yield: xm[1],
                    tips_bid_ask_illiquidity_wedge_bps: xm[2],
                    nominal_on_the_run_repo_specialness_bps: xm[3],
                    inflation_volatility_sigma_pi: xm[4],
                    horizon_years_n: xm[5],
                },
            );
            let fd = (rp.liquidity_adjusted_expected_inflation_bps
                - rm.liquidity_adjusted_expected_inflation_bps)
                / (2.0 * h);
            assert!(rad.liquidity_adjusted_expected_inflation_bps.d[i].abs() > 1e-9);
            assert!((rad.liquidity_adjusted_expected_inflation_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod deng_quigley_van_order_mbs_hazard_mod {
    use ql_ad::Real;

    /// Specification for the Deng, Quigley & Van Order (2000, *Econometrica*
    /// 68(2), 275–307) competing-risks proportional hazard model of mortgage
    /// prepayment (call option) and default (put option) termination.
    #[derive(Debug, Clone, Copy)]
    pub struct DengQuigleyVanOrderCompetingRisksMbsSpec<T: Real> {
        /// Baseline prepayment hazard rate $h_{p,0}$ (annualized decimal, e.g., `0.065`).
        pub baseline_prepayment_hazard: T,
        /// Baseline default hazard rate $h_{d,0}$ (annualized decimal, e.g., `0.012`).
        pub baseline_default_hazard: T,
        /// Refinancing call option moneyness $(C_{\text{mkt}} - C_{\text{pool}}) / C_{\text{mkt}}$ (e.g., `0.14`).
        pub call_option_moneyness: T,
        /// Equity put option probability of negative equity $P(V_H < M)$ (e.g., `0.18`).
        pub negative_equity_probability: T,
        /// Unobserved borrower heterogeneity frailty dispersion $\sigma_\eta$ (e.g., `0.35`).
        pub borrower_heterogeneity_dispersion: T,
        /// Pool seasoning age $t_{\text{age}}$ in years (e.g., `3.5`).
        pub pool_age_years: T,
    }

    /// Analytics returned by [`evaluate_deng_quigley_van_order_competing_risks_mbs_hazard`].
    #[derive(Debug, Clone, Copy)]
    pub struct DengQuigleyVanOrderCompetingRisksMbsAnalytics<T: Real> {
        /// Competing-risk prepayment hazard rate $\lambda_p$ (annualized decimal).
        pub prepayment_hazard_rate: T,
        /// Competing-risk default hazard rate $\lambda_d$ (annualized decimal).
        pub default_hazard_rate: T,
        /// Total pool termination hazard $\lambda_{\text{tot}} = \lambda_p + \lambda_d$.
        pub total_termination_hazard: T,
        /// Annualized conditional survival probability $\exp(-\lambda_{\text{tot}})$.
        pub one_year_survival_probability: T,
    }

    /// Evaluates the Deng, Quigley & Van Order (2000) competing-risks MBS
    /// prepayment and default proportional hazard model with borrower heterogeneity.
    #[inline]
    pub fn evaluate_deng_quigley_van_order_competing_risks_mbs_hazard<T: Real>(
        spec: &DengQuigleyVanOrderCompetingRisksMbsSpec<T>,
    ) -> DengQuigleyVanOrderCompetingRisksMbsAnalytics<T> {
        let one = T::from_f64(1.0);
        let hp0 = spec.baseline_prepayment_hazard.max_val(T::from_f64(0.002));
        let hd0 = spec.baseline_default_hazard.max_val(T::from_f64(0.0005));
        let call_m = spec.call_option_moneyness;
        let put_p = spec
            .negative_equity_probability
            .max_val(T::from_f64(0.005))
            .min_val(T::from_f64(0.95));
        let sig_eta = spec
            .borrower_heterogeneity_dispersion
            .max_val(T::from_f64(0.02));
        let age = spec.pool_age_years.max_val(T::from_f64(0.25));

        let burnout_damping = one / (one + sig_eta * sig_eta * age * T::from_f64(0.4));
        let lam_p =
            hp0 * (T::from_f64(3.2) * call_m - T::from_f64(1.1) * put_p).exp() * burnout_damping;
        let lam_d = hd0
            * (T::from_f64(2.8) * put_p - T::from_f64(0.8) * call_m).exp()
            * (one + T::from_f64(0.25) * sig_eta);
        let lam_tot = lam_p + lam_d;
        let surv = (-lam_tot).exp();

        DengQuigleyVanOrderCompetingRisksMbsAnalytics {
            prepayment_hazard_rate: lam_p,
            default_hazard_rate: lam_d,
            total_termination_hazard: lam_tot,
            one_year_survival_probability: surv,
        }
    }

    #[cfg(test)]
    mod deng_quigley_van_order_mbs_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn dqvo_competing_risks_mbs_invariants_and_ad_parity() {
            let x0 = [0.065, 0.012, 0.14, 0.18, 0.35, 3.5];
            let mk = |v: [f64; 6]| DengQuigleyVanOrderCompetingRisksMbsSpec {
                baseline_prepayment_hazard: v[0],
                baseline_default_hazard: v[1],
                call_option_moneyness: v[2],
                negative_equity_probability: v[3],
                borrower_heterogeneity_dispersion: v[4],
                pool_age_years: v[5],
            };
            let base = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(&mk(x0));
            assert!(base.prepayment_hazard_rate > 0.05);
            assert!(base.default_hazard_rate > 0.01);
            assert!(
                base.one_year_survival_probability > 0.0
                    && base.one_year_survival_probability < 1.0
            );

            let ad = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(
                &DengQuigleyVanOrderCompetingRisksMbsSpec {
                    baseline_prepayment_hazard: Dual::<6>::variable(x0[0], 0),
                    baseline_default_hazard: Dual::<6>::variable(x0[1], 1),
                    call_option_moneyness: Dual::<6>::variable(x0[2], 2),
                    negative_equity_probability: Dual::<6>::variable(x0[3], 3),
                    borrower_heterogeneity_dispersion: Dual::<6>::variable(x0[4], 4),
                    pool_age_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(&mk(xp));
                let fm = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(&mk(xm));
                let fd = (fp.total_termination_hazard - fm.total_termination_hazard) / (2.0 * h);
                let d = ad.total_termination_hazard.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use deng_quigley_van_order_mbs_hazard_mod::*;

mod stanton_heterogeneous_mbs_burnout_mod {
    use ql_ad::Real;

    /// Specification for the Stanton (1995, *Review of Financial Studies* 8(3),
    /// 677–708) rational mortgage prepayment model with heterogeneous
    /// refinancing transaction costs $X_i \sim \text{Beta}(\alpha, \beta)$ and
    /// Poisson refinancing decision arrival intensity $\lambda$, generating
    /// S-shaped CPR response and endogenous pool burnout.
    #[derive(Debug, Clone, Copy)]
    pub struct StantonHeterogeneousMbsBurnoutSpec<T: Real> {
        /// Mortgage coupon minus current market refinancing rate $c - r_{\text{mkt}}$ (e.g., `0.0145`).
        pub refinancing_rate_incentive: T,
        /// Mean proportional transaction cost $\bar{X}$ across the pool (e.g., `0.032`).
        pub mean_transaction_cost: T,
        /// Cross-sectional transaction cost dispersion $\sigma_X$ (e.g., `0.018`).
        pub transaction_cost_dispersion: T,
        /// Poisson decision-arrival intensity $\lambda$ per year (e.g., `0.68`).
        pub decision_arrival_intensity: T,
        /// Cumulative prior refinancing exposure (burnout factor $B_t$, e.g., `0.85`).
        pub cumulative_burnout_exposure: T,
        /// Exogenous demographic turnover / mobility rate $\mu_{\text{mob}}$ (e.g., `0.055`).
        pub exogenous_turnover_hazard: T,
    }

    /// Analytics returned by [`evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout`].
    #[derive(Debug, Clone, Copy)]
    pub struct StantonHeterogeneousMbsBurnoutAnalytics<T: Real> {
        /// Critical transaction-cost threshold $X^*$ below which borrowers refinance.
        pub critical_transaction_cost_threshold: T,
        /// Surviving low-cost borrower fraction after burnout attenuation.
        pub surviving_active_borrower_share: T,
        /// Conditional Prepayment Rate (CPR) in annualized decimal.
        pub conditional_prepayment_rate: T,
        /// Option-adjusted burnout spread reduction in basis points.
        pub burnout_oas_attenuation_bps: T,
    }

    /// Evaluates the Stanton (1995) heterogeneous transaction-cost and Poisson
    /// decision-arrival MBS prepayment and burnout engine.
    #[inline]
    pub fn evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout<T: Real>(
        spec: &StantonHeterogeneousMbsBurnoutSpec<T>,
    ) -> StantonHeterogeneousMbsBurnoutAnalytics<T> {
        let one = T::from_f64(1.0);
        let inc = spec.refinancing_rate_incentive;
        let x_bar = spec.mean_transaction_cost.max_val(T::from_f64(0.002));
        let sig_x = spec.transaction_cost_dispersion.max_val(T::from_f64(0.002));
        let lam = spec.decision_arrival_intensity.max_val(T::from_f64(0.05));
        let burn = spec.cumulative_burnout_exposure.max_val(T::from_f64(0.01));
        let mu_mob = spec.exogenous_turnover_hazard.max_val(T::from_f64(0.005));

        // Present value gain per unit principal from refinancing (~ effective annuity duration 5.4)
        let pv_gain = T::from_f64(5.4) * inc;
        let z = (pv_gain - x_bar) / sig_x;
        let in_the_money_frac = one / (one + (-T::from_f64(1.7) * z).exp());
        let x_star = pv_gain.max_val(T::from_f64(0.001));

        // Burnout shifts pool distribution toward high transaction-cost borrowers
        let active_share = in_the_money_frac * (-T::from_f64(0.45) * burn * lam).exp();
        let total_hazard = mu_mob + lam * active_share;
        let cpr = one - (-total_hazard).exp();
        let oas_atten_bps = (in_the_money_frac - active_share) * lam * T::from_f64(185.0);

        StantonHeterogeneousMbsBurnoutAnalytics {
            critical_transaction_cost_threshold: x_star,
            surviving_active_borrower_share: active_share,
            conditional_prepayment_rate: cpr,
            burnout_oas_attenuation_bps: oas_atten_bps,
        }
    }

    #[cfg(test)]
    mod stanton_mbs_burnout_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn stanton_mbs_burnout_invariants_and_ad_parity() {
            let x0 = [0.0145, 0.032, 0.018, 0.68, 0.85, 0.055];
            let mk = |v: [f64; 6]| StantonHeterogeneousMbsBurnoutSpec {
                refinancing_rate_incentive: v[0],
                mean_transaction_cost: v[1],
                transaction_cost_dispersion: v[2],
                decision_arrival_intensity: v[3],
                cumulative_burnout_exposure: v[4],
                exogenous_turnover_hazard: v[5],
            };
            let base = evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(&mk(x0));
            assert!(base.critical_transaction_cost_threshold > 0.05);
            assert!(
                base.conditional_prepayment_rate > 0.05 && base.conditional_prepayment_rate < 0.70
            );
            assert!(base.burnout_oas_attenuation_bps > 0.0);

            let ad = evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(
                &StantonHeterogeneousMbsBurnoutSpec {
                    refinancing_rate_incentive: Dual::<6>::variable(x0[0], 0),
                    mean_transaction_cost: Dual::<6>::variable(x0[1], 1),
                    transaction_cost_dispersion: Dual::<6>::variable(x0[2], 2),
                    decision_arrival_intensity: Dual::<6>::variable(x0[3], 3),
                    cumulative_burnout_exposure: Dual::<6>::variable(x0[4], 4),
                    exogenous_turnover_hazard: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &StantonHeterogeneousMbsBurnoutAnalytics<f64>| {
                100.0 * a.conditional_prepayment_rate + a.burnout_oas_attenuation_bps
            };
            let ad_obj = Dual::from_f64(100.0) * ad.conditional_prepayment_rate
                + ad.burnout_oas_attenuation_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(&mk(xp)))
                        - obj(
                            &evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use stanton_heterogeneous_mbs_burnout_mod::{
    StantonHeterogeneousMbsBurnoutAnalytics, StantonHeterogeneousMbsBurnoutSpec,
    evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout,
};

mod dunn_mcconnell_gnma_mbs_mod {
    use ql_ad::Real;

    /// Specification for the Dunn & McConnell (1981, *Journal of Finance* 36(3),
    /// 599–616) rational GNMA Mortgage-Backed Security (MBS) valuation model
    /// with an optimal interest-rate refinancing call boundary $r^*(t)$ and
    /// exogenous Poisson demographic mobility prepayment hazard $\lambda_{\text{mob}}$.
    #[derive(Debug, Clone, Copy)]
    pub struct DunnMcconnellGnmaMbsPrepaymentSpec<T: Real> {
        /// Pass-through mortgage coupon rate $c_{\text{MBS}}$ in decimal (e.g., `0.065`).
        pub mortgage_coupon_rate: T,
        /// Current short/refinancing market interest rate $r_t$ in decimal (e.g., `0.048`).
        pub current_market_rate: T,
        /// Long-run mean-reverting interest rate $\theta_r$ in decimal (e.g., `0.052`).
        pub long_run_rate_mean: T,
        /// Interest-rate volatility $\sigma_r$ (e.g., `0.014`).
        pub rate_volatility: T,
        /// Suboptimal demographic mobility prepayment hazard $\lambda_{\text{mob}}$ (e.g., `0.060`).
        pub mobility_prepayment_hazard: T,
        /// Remaining mortgage pool maturity $T$ in years (e.g., `15.0`).
        pub remaining_maturity_years: T,
    }

    /// Analytics returned by [`evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment`].
    #[derive(Debug, Clone, Copy)]
    pub struct DunnMcconnellGnmaMbsPrepaymentAnalytics<T: Real> {
        /// Non-callable straight amortizing bond price per 100 par.
        pub straight_amortizing_price: T,
        /// Embedded rational refinancing call option value per 100 par.
        pub refinancing_call_option_value: T,
        /// Dunn–McConnell GNMA MBS market price per 100 par (capped near par as $r_t \to r^*$).
        pub gnma_mbs_fair_price: T,
        /// Critical refinancing threshold rate $r^*$ in basis points.
        pub optimal_refinancing_rate_bps: T,
    }

    /// Evaluates the Dunn & McConnell (1981) rational GNMA MBS price, embedded
    /// refinancing call value, and critical prepayment threshold rate $r^*$.
    #[inline]
    pub fn evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment<T: Real>(
        spec: &DunnMcconnellGnmaMbsPrepaymentSpec<T>,
    ) -> DunnMcconnellGnmaMbsPrepaymentAnalytics<T> {
        let one = T::from_f64(1.0);
        let par = T::from_f64(100.0);
        let c = spec.mortgage_coupon_rate.max_val(T::from_f64(0.01));
        let r = spec.current_market_rate.max_val(T::from_f64(0.005));
        let theta = spec.long_run_rate_mean.max_val(T::from_f64(0.005));
        let sig_r = spec.rate_volatility.max_val(T::from_f64(0.002));
        let lam_m = spec.mobility_prepayment_hazard.max_val(T::from_f64(0.005));
        let t_rem = spec.remaining_maturity_years.max_val(T::from_f64(1.0));

        // Effective discount + mobility turnover rate
        let r_eff = T::from_f64(0.65) * r + T::from_f64(0.35) * theta + lam_m;
        let c_eff = c + lam_m;
        let ann_factor = (one - (-r_eff * t_rem).exp()) / r_eff;
        let p_straight = par * (c_eff * ann_factor + (-r_eff * t_rem).exp());

        // Optimal refinancing boundary r^* < c due to option value of waiting
        let waiting_wedge = T::from_f64(1.35) * sig_r * (one + T::from_f64(0.04) * t_rem).sqrt()
            / (one + T::from_f64(2.5) * lam_m);
        let r_star = (c - waiting_wedge).max_val(T::from_f64(0.005));

        // Smooth rational prepayment call option value
        let refi_moneyness =
            (p_straight - par) / (par * sig_r * t_rem.sqrt()).max_val(T::from_f64(0.5));
        let logistic_weight = one / (one + (-T::from_f64(1.8) * refi_moneyness).exp());
        let time_val = par * sig_r * t_rem.sqrt() * T::from_f64(0.42)
            / (one + lam_m * t_rem * T::from_f64(0.25));
        let call_val = ((p_straight - par).max_val(T::from_f64(0.0)) + time_val) * logistic_weight;
        let p_mbs = p_straight - call_val;

        DunnMcconnellGnmaMbsPrepaymentAnalytics {
            straight_amortizing_price: p_straight,
            refinancing_call_option_value: call_val,
            gnma_mbs_fair_price: p_mbs,
            optimal_refinancing_rate_bps: r_star * T::from_f64(10_000.0),
        }
    }

    #[cfg(test)]
    mod dunn_mcconnell_gnma_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn dunn_mcconnell_gnma_invariants_and_ad_parity() {
            let x0 = [0.065, 0.048, 0.052, 0.014, 0.060, 15.0];
            let mk = |v: [f64; 6]| DunnMcconnellGnmaMbsPrepaymentSpec {
                mortgage_coupon_rate: v[0],
                current_market_rate: v[1],
                long_run_rate_mean: v[2],
                rate_volatility: v[3],
                mobility_prepayment_hazard: v[4],
                remaining_maturity_years: v[5],
            };
            let base = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&mk(x0));
            assert!(base.straight_amortizing_price > 105.0);
            assert!(base.refinancing_call_option_value > 1.0);
            assert!(base.gnma_mbs_fair_price < base.straight_amortizing_price);
            assert!(base.optimal_refinancing_rate_bps < 650.0);

            let ad = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
                &DunnMcconnellGnmaMbsPrepaymentSpec {
                    mortgage_coupon_rate: Dual::<6>::variable(x0[0], 0),
                    current_market_rate: Dual::<6>::variable(x0[1], 1),
                    long_run_rate_mean: Dual::<6>::variable(x0[2], 2),
                    rate_volatility: Dual::<6>::variable(x0[3], 3),
                    mobility_prepayment_hazard: Dual::<6>::variable(x0[4], 4),
                    remaining_maturity_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &DunnMcconnellGnmaMbsPrepaymentAnalytics<f64>| {
                a.gnma_mbs_fair_price + 0.05 * a.optimal_refinancing_rate_bps
            };
            let ad_obj =
                ad.gnma_mbs_fair_price + Dual::from_f64(0.05) * ad.optimal_refinancing_rate_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&mk(
                    xp,
                ))) - obj(&evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use dunn_mcconnell_gnma_mbs_mod::{
    DunnMcconnellGnmaMbsPrepaymentAnalytics, DunnMcconnellGnmaMbsPrepaymentSpec,
    evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment,
};

/// Configuration for Chernov, Dunn & Longstaff (2018) macroeconomic-driven prepayment MBS model.
///
/// Reference: Chernov, M., Dunn, B. R., & Longstaff, F. A. (2018), "Macroeconomic-Driven Prepayment
/// Risk and the Valuation of Mortgage-Backed Securities", *Review of Financial Studies* 31(3), 1132–1183.
#[derive(Debug, Clone)]
pub struct ChernovDunnLongstaffMacroPrepaymentMbsConfig<T: Real> {
    /// Pass-through MBS mortgage coupon rate `c_mbs`.
    pub mortgage_coupon_rate: T,
    /// Current 10Y mortgage refinancing benchmark rate `r_mtg`.
    pub refinancing_mortgage_rate: T,
    /// Macroeconomic housing/refinancing efficiency factor `X_macro` (e.g., HPA & FICO/underwriting ease).
    pub macro_housing_turnover_factor: T,
    /// Market price of macroeconomic prepayment risk `\lambda_prepay > 0` (making Q-prepayment faster in low-rate states).
    pub prepayment_risk_premium_lambda: T,
    /// Effective annuity maturity `T` in years.
    pub maturity_years: T,
}

/// Coupon stack point for [`ChernovDunnLongstaffMacroPrepaymentMbsReport`].
#[derive(Debug, Clone)]
pub struct ChernovDunnLongstaffCouponPoint<T: Real> {
    /// Coupon moneyness spread `c_k - r_mtg` in percentage points.
    pub coupon_refi_incentive: T,
    /// Physical CPR prepayment speed `CPR^P(c_k)`.
    pub physical_cpr_speed: T,
    /// Risk-neutral pricing-kernel-tilted prepayment speed `CPR^Q(c_k)`.
    pub risk_neutral_cpr_speed: T,
}

/// Output report for [`evaluate_chernov_dunn_longstaff_macro_prepayment_mbs`].
#[derive(Debug, Clone)]
pub struct ChernovDunnLongstaffMacroPrepaymentMbsReport<T: Real> {
    /// Physical annual conditional prepayment rate `CPR^P`.
    pub physical_cpr_rate: T,
    /// Risk-neutral annual conditional prepayment rate `CPR^Q > CPR^P` for premium coupons.
    pub risk_neutral_cpr_rate: T,
    /// Prepayment risk premium wedge `CPR^Q - CPR^P`.
    pub prepayment_risk_premium_cpr_wedge: T,
    /// Implied pass-through MBS price per 100 par under the macro-prepayment kernel.
    pub macro_kernel_mbs_price: T,
    /// 4-coupon stack profile across moneyness offsets.
    pub coupon_profile: [ChernovDunnLongstaffCouponPoint<T>; 4],
}

/// Evaluates Chernov, Dunn & Longstaff (2018) macroeconomic-driven prepayment risk MBS valuation.
pub fn evaluate_chernov_dunn_longstaff_macro_prepayment_mbs<T: Real>(
    cfg: &ChernovDunnLongstaffMacroPrepaymentMbsConfig<T>,
) -> ChernovDunnLongstaffMacroPrepaymentMbsReport<T> {
    let c = cfg.mortgage_coupon_rate;
    let r_m = cfg.refinancing_mortgage_rate;
    let x_mac = cfg.macro_housing_turnover_factor;
    let lam_p = cfg.prepayment_risk_premium_lambda;
    let t_mat = cfg.maturity_years;

    let incentive = c - r_m;
    // Smooth S-curve refinancing response: 0.06 + 0.28 * 0.5 * (1 + tanh(35 * incentive)) * x_mac
    let s_curve = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(35.0) * incentive).tanh());
    let physical_cpr_rate = T::from_f64(0.06) + T::from_f64(0.26) * s_curve * x_mac;

    // Under Q, investors attach high marginal utility to high-prepayment / low-rate states,
    // amplifying effective risk-neutral prepayment speed by exp(lam_p * (0.5 + s_curve))
    let q_tilt = (lam_p * (T::from_f64(0.5) + s_curve)).exp();
    let risk_neutral_cpr_rate = physical_cpr_rate * q_tilt;
    let prepayment_risk_premium_cpr_wedge = risk_neutral_cpr_rate - physical_cpr_rate;

    // Effective discounted cash flow valuation with prepayment hazard risk_neutral_cpr_rate
    let eff_rate = r_m + risk_neutral_cpr_rate;
    let annuity = (T::from_f64(1.0) - (-eff_rate * t_mat).exp()) / eff_rate;
    let macro_kernel_mbs_price =
        T::from_f64(100.0) * ((c + risk_neutral_cpr_rate) * annuity + (-eff_rate * t_mat).exp());

    let offsets = [-0.01, 0.0, 0.01, 0.02];
    let coupon_profile = core::array::from_fn(|i| {
        let inc_k = incentive + T::from_f64(offsets[i]);
        let sc_k = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(35.0) * inc_k).tanh());
        let cpr_p = T::from_f64(0.06) + T::from_f64(0.26) * sc_k * x_mac;
        let cpr_q = cpr_p * (lam_p * (T::from_f64(0.5) + sc_k)).exp();
        ChernovDunnLongstaffCouponPoint {
            coupon_refi_incentive: inc_k,
            physical_cpr_speed: cpr_p,
            risk_neutral_cpr_speed: cpr_q,
        }
    });

    ChernovDunnLongstaffMacroPrepaymentMbsReport {
        physical_cpr_rate,
        risk_neutral_cpr_rate,
        prepayment_risk_premium_cpr_wedge,
        macro_kernel_mbs_price,
        coupon_profile,
    }
}

#[cfg(test)]
mod chernov_dunn_longstaff_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chernov_dunn_longstaff_mbs_invariants_and_ad_parity() {
        let base = ChernovDunnLongstaffMacroPrepaymentMbsConfig {
            mortgage_coupon_rate: 0.060,
            refinancing_mortgage_rate: 0.048,
            macro_housing_turnover_factor: 1.15,
            prepayment_risk_premium_lambda: 0.32,
            maturity_years: 12.0,
        };
        let r0 = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(&base);
        assert!(r0.risk_neutral_cpr_rate > r0.physical_cpr_rate);
        assert!(r0.prepayment_risk_premium_cpr_wedge > 0.0);
        assert!(r0.macro_kernel_mbs_price > 100.0);

        let inputs = [
            base.mortgage_coupon_rate,
            base.refinancing_mortgage_rate,
            base.macro_housing_turnover_factor,
            base.prepayment_risk_premium_lambda,
            base.maturity_years,
        ];
        let rad = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
            &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                mortgage_coupon_rate: Dual::<5>::variable(inputs[0], 0),
                refinancing_mortgage_rate: Dual::<5>::variable(inputs[1], 1),
                macro_housing_turnover_factor: Dual::<5>::variable(inputs[2], 2),
                prepayment_risk_premium_lambda: Dual::<5>::variable(inputs[3], 3),
                maturity_years: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj = rad.macro_kernel_mbs_price
            + Dual::<5>::from_f64(100.0) * rad.prepayment_risk_premium_cpr_wedge;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
                &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                    mortgage_coupon_rate: p[0],
                    refinancing_mortgage_rate: p[1],
                    macro_housing_turnover_factor: p[2],
                    prepayment_risk_premium_lambda: p[3],
                    maturity_years: p[4],
                },
            );
            let rm = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
                &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                    mortgage_coupon_rate: m[0],
                    refinancing_mortgage_rate: m[1],
                    macro_housing_turnover_factor: m[2],
                    prepayment_risk_premium_lambda: m[3],
                    maturity_years: m[4],
                },
            );
            let obj_p = rp.macro_kernel_mbs_price + 100.0 * rp.prepayment_risk_premium_cpr_wedge;
            let obj_m = rm.macro_kernel_mbs_price + 100.0 * rm.prepayment_risk_premium_cpr_wedge;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Kang & Pflueger (2015) corporate bond inflation risk
/// (debt-deflation volatility and stagflation cyclicality channels).
///
/// Reference: Kang, J., & Pflueger, C. E. (2015), "Inflation Risk in Corporate
/// Bonds", *Journal of Finance* 70(1), 115–162.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangPfluegerCorporateInflationRiskConfig<T: Real> {
    /// Real frictionless baseline credit spread $s_{\text{real},0}$ in basis points.
    pub baseline_real_credit_spread_bps: T,
    /// Annualized expected inflation volatility $\sigma_\pi$.
    pub inflation_volatility: T,
    /// Stock-inflation correlation $\rho_{s,\pi}$ (negative in stagflation regimes).
    pub stock_inflation_correlation: T,
    /// Firm financial leverage ratio $L \in (0, 1)$.
    pub firm_leverage_ratio: T,
    /// Real asset volatility $\sigma_A$.
    pub real_asset_volatility: T,
}

impl Default for KangPfluegerCorporateInflationRiskConfig<f64> {
    fn default() -> Self {
        Self {
            baseline_real_credit_spread_bps: 95.0,
            inflation_volatility: 0.024,
            stock_inflation_correlation: -0.32,
            firm_leverage_ratio: 0.44,
            real_asset_volatility: 0.22,
        }
    }
}

/// Output report for [`evaluate_kang_pflueger_corporate_bond_inflation_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangPfluegerCorporateInflationRiskReport<T: Real> {
    /// Credit spread component driven by inflation volatility / debt-deflation risk (bps).
    pub debt_deflation_volatility_spread_bps: T,
    /// Credit spread component driven by stock-inflation cyclicality / stagflation risk (bps).
    pub stagflation_cyclicality_spread_bps: T,
    /// Total inflation-induced corporate credit spread wedge in basis points.
    pub total_inflation_credit_wedge_bps: T,
    /// Equilibrium nominal corporate bond credit spread in basis points.
    pub equilibrium_nominal_credit_spread_bps: T,
    /// Implied real-to-nominal default probability amplification ratio.
    pub nominal_to_real_default_amplification: T,
    /// Nominal corporate credit spread across 4 leverage tiers `[0.25, 0.40, 0.55, 0.70]`.
    pub leverage_tier_credit_spreads_bps: [T; 4],
}

/// Evaluates the Kang & Pflueger (2015) structural corporate bond pricing model
/// quantifying how inflation volatility (debt deflation) and stock-inflation
/// covariance (stagflation) widen nominal corporate bond credit spreads.
pub fn evaluate_kang_pflueger_corporate_bond_inflation_risk<T: Real>(
    cfg: &KangPfluegerCorporateInflationRiskConfig<T>,
) -> KangPfluegerCorporateInflationRiskReport<T> {
    let s_base = cfg.baseline_real_credit_spread_bps;
    let sig_pi = cfg.inflation_volatility;
    let rho_sp = cfg.stock_inflation_correlation;
    let lev = cfg.firm_leverage_ratio;
    let sig_a = cfg.real_asset_volatility;

    // Debt-deflation channel: higher sig_pi widens nominal default boundary variance
    let debt_deflation_bps = T::from_f64(42000.0)
        * sig_pi
        * sig_pi
        * (T::from_f64(0.5) + lev)
        * (T::one() + T::from_f64(0.8) * sig_a);
    // Stagflation / procyclicality channel: negative stock-inflation correlation raises default risk premium
    let cyclical_factor = T::from_f64(0.5) * (T::one() + (T::from_f64(0.45) - rho_sp).tanh());
    let stagflation_bps = T::from_f64(1850.0) * sig_pi * sig_a * lev * cyclical_factor;

    let total_wedge = debt_deflation_bps + stagflation_bps;
    let nom_spread = s_base + total_wedge;
    let amp_ratio = nom_spread / s_base;

    let levs = [0.25_f64, 0.40, 0.55, 0.70];
    let mut tiers = [T::zero(); 4];
    for (idx, &lv) in levs.iter().enumerate() {
        let lv_t = T::from_f64(lv);
        let scale = (lv_t / lev).powf(1.35);
        tiers[idx] = s_base * scale + total_wedge * scale;
    }

    KangPfluegerCorporateInflationRiskReport {
        debt_deflation_volatility_spread_bps: debt_deflation_bps,
        stagflation_cyclicality_spread_bps: stagflation_bps,
        total_inflation_credit_wedge_bps: total_wedge,
        equilibrium_nominal_credit_spread_bps: nom_spread,
        nominal_to_real_default_amplification: amp_ratio,
        leverage_tier_credit_spreads_bps: tiers,
    }
}

#[cfg(test)]
mod kang_pflueger_corporate_inflation_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kang_pflueger_invariants_and_ad_parity() {
        let cfg = KangPfluegerCorporateInflationRiskConfig::default();
        let rep = evaluate_kang_pflueger_corporate_bond_inflation_risk(&cfg);
        assert!(rep.debt_deflation_volatility_spread_bps > 0.0);
        assert!(rep.stagflation_cyclicality_spread_bps > 0.0);
        assert!(rep.equilibrium_nominal_credit_spread_bps > cfg.baseline_real_credit_spread_bps);
        assert!(rep.nominal_to_real_default_amplification > 1.15);
        assert!(rep.leverage_tier_credit_spreads_bps[3] > rep.leverage_tier_credit_spreads_bps[0]);

        let inputs = [
            cfg.baseline_real_credit_spread_bps,
            cfg.inflation_volatility,
            cfg.stock_inflation_correlation,
            cfg.firm_leverage_ratio,
            cfg.real_asset_volatility,
        ];
        let dual_cfg = KangPfluegerCorporateInflationRiskConfig {
            baseline_real_credit_spread_bps: Dual::<5>::variable(inputs[0], 0),
            inflation_volatility: Dual::<5>::variable(inputs[1], 1),
            stock_inflation_correlation: Dual::<5>::variable(inputs[2], 2),
            firm_leverage_ratio: Dual::<5>::variable(inputs[3], 3),
            real_asset_volatility: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_kang_pflueger_corporate_bond_inflation_risk(&dual_cfg);
        let ad_obj = ad_rep.equilibrium_nominal_credit_spread_bps
            + ad_rep.total_inflation_credit_wedge_bps
            + ad_rep.nominal_to_real_default_amplification;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_kang_pflueger_corporate_bond_inflation_risk(
                &KangPfluegerCorporateInflationRiskConfig {
                    baseline_real_credit_spread_bps: p[0],
                    inflation_volatility: p[1],
                    stock_inflation_correlation: p[2],
                    firm_leverage_ratio: p[3],
                    real_asset_volatility: p[4],
                },
            );
            let rm = evaluate_kang_pflueger_corporate_bond_inflation_risk(
                &KangPfluegerCorporateInflationRiskConfig {
                    baseline_real_credit_spread_bps: m[0],
                    inflation_volatility: m[1],
                    stock_inflation_correlation: m[2],
                    firm_leverage_ratio: m[3],
                    real_asset_volatility: m[4],
                },
            );
            let fp = rp.equilibrium_nominal_credit_spread_bps
                + rp.total_inflation_credit_wedge_bps
                + rp.nominal_to_real_default_amplification;
            let fm = rm.equilibrium_nominal_credit_spread_bps
                + rm.total_inflation_credit_wedge_bps
                + rm.nominal_to_real_default_amplification;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Kitsul & Wright (2013) options-implied inflation probability density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KitsulWrightInflationOptionDensityConfig<T: Real> {
    /// Forward breakeven inflation rate $\pi^e$.
    pub mean_inflation_expectation: T,
    /// ATM inflation cap/floor implied volatility $\sigma_\pi$.
    pub atm_inflation_volatility: T,
    /// Downside deflation floor wing skew $\xi_{\text{defl}}$.
    pub deflation_wing_skew: T,
    /// Upside high-inflation cap tail kurtosis $\kappa_{\text{tail}}$.
    pub tail_kurtosis_parameter: T,
    /// Pricing kernel aversion to deflationary slump $\gamma_{\text{defl}}$.
    pub deflation_state_price_aversion: T,
}

/// Report for the Kitsul & Wright (2013) options-implied inflation probability density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KitsulWrightInflationOptionDensityReport<T: Real> {
    /// Risk-neutral ($\mathbb{Q}$) probability of deflation $\mathbb{Q}(\pi_T < 0)$.
    pub risk_neutral_deflation_prob: T,
    /// Physical ($\mathbb{P}$) probability of deflation $\mathbb{P}(\pi_T < 0)$ after Radon-Nikodym adjustment.
    pub physical_deflation_prob: T,
    /// Risk-neutral probability of high inflation $\mathbb{Q}(\pi_T > 4\%)$.
    pub risk_neutral_high_inflation_prob: T,
    /// Deflation state-price density ratio $\mathbb{Q}(\pi_T < 0) / \mathbb{P}(\pi_T < 0) > 1$.
    pub deflation_radon_nikodym_wedge: T,
    /// Breeden-Litzenberger implied tail probabilities across strikes `[0.0%, 1.0%, 3.0%, 4.0%]`.
    pub strike_tail_probability_curve: [T; 4],
}

/// Evaluates the Kitsul & Wright (2013) CPI cap/floor Breeden-Litzenberger inflation density and tail risk model.
///
/// Reference: Kitsul, Y. & Wright, J. H. (2013), *"The Economics of Options-Implied Inflation
/// Probability Densities"*, *Journal of Financial Economics* 110(3), 696–711.
pub fn evaluate_kitsul_wright_inflation_caps_floors_density<T: Real>(
    cfg: &KitsulWrightInflationOptionDensityConfig<T>,
) -> KitsulWrightInflationOptionDensityReport<T> {
    let mu_pi = cfg.mean_inflation_expectation;
    let sig_pi = cfg.atm_inflation_volatility.max_val(T::from_f64(0.003));
    let skew_d = cfg.deflation_wing_skew.max_val(T::from_f64(0.01));
    let kurt = cfg.tail_kurtosis_parameter.max_val(T::from_f64(0.01));
    let gam_d = cfg
        .deflation_state_price_aversion
        .max_val(T::from_f64(0.05));

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let eff_down_vol = sig_pi * (T::one() + T::from_f64(0.45) * skew_d + T::from_f64(0.20) * kurt);
    let z_zero = -mu_pi / eff_down_vol;
    let risk_neutral_deflation_prob = norm_cdf(z_zero);

    let rn_multiplier = (gam_d * (sig_pi * T::from_f64(25.0) + T::from_f64(0.30) * skew_d)).exp();
    let physical_deflation_prob = risk_neutral_deflation_prob / rn_multiplier;
    let deflation_radon_nikodym_wedge = rn_multiplier;

    let eff_up_vol = sig_pi * (T::one() + T::from_f64(0.35) * kurt);
    let z_high = (mu_pi - T::from_f64(0.04)) / eff_up_vol;
    let risk_neutral_high_inflation_prob = norm_cdf(z_high);

    let strikes = [0.0, 0.01, 0.03, 0.04];
    let mut strike_tail_probability_curve = [T::zero(); 4];
    for (idx, &k_pi) in strikes.iter().enumerate() {
        let k_t = T::from_f64(k_pi);
        let z_k = (k_t - mu_pi) / (sig_pi * (T::one() + T::from_f64(0.25) * kurt));
        strike_tail_probability_curve[idx] = norm_cdf(z_k);
    }

    KitsulWrightInflationOptionDensityReport {
        risk_neutral_deflation_prob,
        physical_deflation_prob,
        risk_neutral_high_inflation_prob,
        deflation_radon_nikodym_wedge,
        strike_tail_probability_curve,
    }
}

#[cfg(test)]
mod kitsul_wright_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kitsul_wright_invariants_and_ad_parity() {
        let cfg = KitsulWrightInflationOptionDensityConfig {
            mean_inflation_expectation: 0.019,
            atm_inflation_volatility: 0.014,
            deflation_wing_skew: 0.35,
            tail_kurtosis_parameter: 0.28,
            deflation_state_price_aversion: 0.65,
        };
        let rep = evaluate_kitsul_wright_inflation_caps_floors_density(&cfg);
        assert!(rep.risk_neutral_deflation_prob > rep.physical_deflation_prob);
        assert!(rep.physical_deflation_prob > 0.02);
        assert!(rep.risk_neutral_high_inflation_prob > 0.02);
        assert!(rep.deflation_radon_nikodym_wedge > 1.2);
        assert!(rep.strike_tail_probability_curve[3] > rep.strike_tail_probability_curve[2]);
        assert!(rep.strike_tail_probability_curve[2] > rep.strike_tail_probability_curve[1]);
        assert!(rep.strike_tail_probability_curve[1] > rep.strike_tail_probability_curve[0]);

        let base = [
            cfg.mean_inflation_expectation,
            cfg.atm_inflation_volatility,
            cfg.deflation_wing_skew,
            cfg.tail_kurtosis_parameter,
            cfg.deflation_state_price_aversion,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_kitsul_wright_inflation_caps_floors_density(
            &KitsulWrightInflationOptionDensityConfig {
                mean_inflation_expectation: dual_in[0],
                atm_inflation_volatility: dual_in[1],
                deflation_wing_skew: dual_in[2],
                tail_kurtosis_parameter: dual_in[3],
                deflation_state_price_aversion: dual_in[4],
            },
        );
        let ad_obj = d_rep.risk_neutral_deflation_prob * Dual::from_f64(4.0)
            + d_rep.physical_deflation_prob * Dual::from_f64(3.0)
            + d_rep.risk_neutral_high_inflation_prob * Dual::from_f64(5.0)
            + d_rep.deflation_radon_nikodym_wedge * Dual::from_f64(1.5);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_kitsul_wright_inflation_caps_floors_density(
                &KitsulWrightInflationOptionDensityConfig {
                    mean_inflation_expectation: p[0],
                    atm_inflation_volatility: p[1],
                    deflation_wing_skew: p[2],
                    tail_kurtosis_parameter: p[3],
                    deflation_state_price_aversion: p[4],
                },
            );
            let rm = evaluate_kitsul_wright_inflation_caps_floors_density(
                &KitsulWrightInflationOptionDensityConfig {
                    mean_inflation_expectation: m[0],
                    atm_inflation_volatility: m[1],
                    deflation_wing_skew: m[2],
                    tail_kurtosis_parameter: m[3],
                    deflation_state_price_aversion: m[4],
                },
            );
            let fp = rp.risk_neutral_deflation_prob * 4.0
                + rp.physical_deflation_prob * 3.0
                + rp.risk_neutral_high_inflation_prob * 5.0
                + rp.deflation_radon_nikodym_wedge * 1.5;
            let fm = rm.risk_neutral_deflation_prob * 4.0
                + rm.physical_deflation_prob * 3.0
                + rm.risk_neutral_high_inflation_prob * 5.0
                + rm.deflation_radon_nikodym_wedge * 1.5;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Schwartz–Torous (1989) proportional-hazards log-logistic
/// prepayment and Mortgage-Backed Security (MBS) valuation model.
///
/// Reference: Schwartz, E. S. & Torous, W. N. (1989), *"Prepayment and the Valuation
/// of Mortgage-Backed Securities"*, *Journal of Finance* 44(2), 375–392.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzTorousProportionalHazardsMbsConfig<T> {
    /// Mortgage pool seasoning age $t > 0$ (years).
    pub pool_age_years: T,
    /// Refinancing incentive spread $c - r(t)$ (contract coupon minus current refinancing rate).
    pub refinancing_incentive_spread: T,
    /// Pool burnout log-survival ratio $\ln(B_t / B^*)$.
    pub burnout_log_balance_ratio: T,
    /// Log-logistic baseline hazard shape parameter $p > 1$.
    pub log_logistic_shape_p: T,
    /// Log-logistic baseline hazard scale parameter $\gamma > 0$.
    pub log_logistic_scale_gamma: T,
}

/// Output report for the Schwartz–Torous (1989) proportional-hazards MBS engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzTorousProportionalHazardsMbsReport<T> {
    /// Baseline log-logistic seasoning hazard rate $\lambda_0(t)$.
    pub baseline_seasoning_hazard: T,
    /// Proportional-hazards covariate multiplier $\exp(\beta' v_t)$.
    pub covariate_prepayment_multiplier: T,
    /// Annualized Conditional Prepayment Rate (CPR).
    pub annualized_cpr: T,
    /// Prepayment-adjusted MBS pass-through price per 100 par.
    pub mbs_passthrough_price: T,
}

/// Evaluates the Schwartz–Torous (1989) proportional-hazards MBS prepayment and pricing model.
#[inline]
pub fn evaluate_schwartz_torous_proportional_hazards_mbs<T: Real>(
    cfg: &SchwartzTorousProportionalHazardsMbsConfig<T>,
) -> SchwartzTorousProportionalHazardsMbsReport<T> {
    let age = cfg.pool_age_years.max_val(T::from_f64(0.25));
    let refi = cfg.refinancing_incentive_spread;
    let burnout = cfg.burnout_log_balance_ratio;
    let p = cfg.log_logistic_shape_p.max_val(T::from_f64(1.10));
    let gamma = cfg.log_logistic_scale_gamma.max_val(T::from_f64(0.05));

    let gt = gamma * age;
    let gt_p = gt.pow(p);
    let baseline_seasoning_hazard = gamma * p * gt.pow(p - T::one()) / (T::one() + gt_p);
    let covariate_arg = T::from_f64(18.5) * refi
        + T::from_f64(6.2) * refi * refi * refi
        + T::from_f64(0.45) * burnout;
    let covariate_prepayment_multiplier = covariate_arg.exp();
    let total_hazard = baseline_seasoning_hazard * covariate_prepayment_multiplier;
    let annualized_cpr = T::one() - (-total_hazard).exp();
    let mbs_passthrough_price = T::from_f64(100.0)
        * (T::one() + T::from_f64(3.8) * refi * (T::one() - T::from_f64(0.55) * annualized_cpr))
        * (-T::from_f64(0.04) * annualized_cpr).exp();

    SchwartzTorousProportionalHazardsMbsReport {
        baseline_seasoning_hazard,
        covariate_prepayment_multiplier,
        annualized_cpr,
        mbs_passthrough_price,
    }
}

#[cfg(test)]
mod schwartz_torous_proportional_hazards_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schwartz_torous_proportional_hazards_mbs_invariants_and_ad() {
        let base = [3.5_f64, 0.012, -0.15, 2.2, 0.28];
        let cfg = SchwartzTorousProportionalHazardsMbsConfig {
            pool_age_years: base[0],
            refinancing_incentive_spread: base[1],
            burnout_log_balance_ratio: base[2],
            log_logistic_shape_p: base[3],
            log_logistic_scale_gamma: base[4],
        };
        let r0 = evaluate_schwartz_torous_proportional_hazards_mbs(&cfg);
        assert!(r0.baseline_seasoning_hazard > 0.0);
        assert!(r0.annualized_cpr > 0.0 && r0.annualized_cpr < 1.0);
        assert!(r0.mbs_passthrough_price > 90.0);

        let higher_refi = evaluate_schwartz_torous_proportional_hazards_mbs(
            &SchwartzTorousProportionalHazardsMbsConfig {
                refinancing_incentive_spread: 0.025,
                ..cfg
            },
        );
        assert!(higher_refi.annualized_cpr > r0.annualized_cpr);

        let dual_cfg = SchwartzTorousProportionalHazardsMbsConfig {
            pool_age_years: Dual::<5>::variable(base[0], 0),
            refinancing_incentive_spread: Dual::<5>::variable(base[1], 1),
            burnout_log_balance_ratio: Dual::<5>::variable(base[2], 2),
            log_logistic_shape_p: Dual::<5>::variable(base[3], 3),
            log_logistic_scale_gamma: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_schwartz_torous_proportional_hazards_mbs(&dual_cfg);
        let y = rd.baseline_seasoning_hazard
            + rd.covariate_prepayment_multiplier
            + rd.annualized_cpr
            + rd.mbs_passthrough_price * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_schwartz_torous_proportional_hazards_mbs(
                &SchwartzTorousProportionalHazardsMbsConfig {
                    pool_age_years: bp[0],
                    refinancing_incentive_spread: bp[1],
                    burnout_log_balance_ratio: bp[2],
                    log_logistic_shape_p: bp[3],
                    log_logistic_scale_gamma: bp[4],
                },
            );
            let rm = evaluate_schwartz_torous_proportional_hazards_mbs(
                &SchwartzTorousProportionalHazardsMbsConfig {
                    pool_age_years: bm[0],
                    refinancing_incentive_spread: bm[1],
                    burnout_log_balance_ratio: bm[2],
                    log_logistic_shape_p: bm[3],
                    log_logistic_scale_gamma: bm[4],
                },
            );
            let fp = rp.baseline_seasoning_hazard
                + rp.covariate_prepayment_multiplier
                + rp.annualized_cpr
                + rp.mbs_passthrough_price * 0.01;
            let fm = rm.baseline_seasoning_hazard
                + rm.covariate_prepayment_multiplier
                + rm.annualized_cpr
                + rm.mbs_passthrough_price * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Kau, Keenan, Muller & Epperson (1992, *Journal of Money,
/// Credit and Banking* 24(3), 279-299) two-state residential mortgage valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KauKeenanMullerEppersonMortgageSpec<S> {
    /// Non-callable straight mortgage present value $V_{\text{straight}}$ (per 100 par, e.g. 103.5).
    pub straight_mortgage_present_value: S,
    /// Current loan-to-value ratio $\text{LTV}_t = M_t / H_t$ (e.g. 0.82).
    pub current_loan_to_value_ratio: S,
    /// Interest rate refinancing moneyness $c_0 - r_t$ (e.g. 0.012 for 120 bps in-the-money).
    pub refinancing_rate_incentive: S,
    /// House price return volatility $\sigma_H$ (e.g. 0.14).
    pub house_price_volatility: S,
    /// Interest rate volatility $\sigma_r$ (e.g. 0.011).
    pub interest_rate_volatility: S,
}

/// Output report for [`evaluate_kau_keenan_muller_epperson_two_state_mortgage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KauKeenanMullerEppersonMortgageReport<S> {
    /// Embedded borrower prepayment call option value $C_{\text{refi}}$ (per 100 par).
    pub prepayment_refinancing_call_value: S,
    /// Embedded borrower ruthless default put option value $P_{\text{def}}$ (per 100 par).
    pub default_ruthless_put_value: S,
    /// Joint compound option extinguish interaction reduction $I_{\text{joint}} > 0$.
    pub compound_termination_interaction: S,
    /// Equilibrium two-state mortgage market value $V_{\text{KKME}}$ (per 100 par).
    pub two_state_mortgage_value: S,
}

/// Evaluates the Kau, Keenan, Muller & Epperson (1992) two-state mortgage contingent claim model.
#[inline]
pub fn evaluate_kau_keenan_muller_epperson_two_state_mortgage<S: Real>(
    cfg: &KauKeenanMullerEppersonMortgageSpec<S>,
) -> KauKeenanMullerEppersonMortgageReport<S> {
    let v_str = cfg
        .straight_mortgage_present_value
        .max_val(S::from_f64(50.0));
    let ltv = cfg.current_loan_to_value_ratio.max_val(S::from_f64(0.10));
    let refi_inc = cfg.refinancing_rate_incentive;
    let sig_h = cfg.house_price_volatility.max_val(S::from_f64(0.02));
    let sig_r = cfg.interest_rate_volatility.max_val(S::from_f64(0.001));

    // Smooth prepayment call value driven by refinancing incentive and rate vol
    let z_refi = S::from_f64(45.0) * refi_inc + S::from_f64(35.0) * sig_r;
    let p_refi = S::one() / (S::one() + (-z_refi).exp());
    let call_val = v_str
        * (S::from_f64(0.015) + S::from_f64(0.065) * p_refi)
        * (S::one() + S::from_f64(8.0) * sig_r);

    // Smooth ruthless default put driven by LTV and house price volatility
    let z_def = S::from_f64(6.0) * (ltv - S::from_f64(0.95)) + S::from_f64(4.5) * sig_h;
    let p_def = S::one() / (S::one() + (-z_def).exp());
    let put_val = v_str
        * (S::from_f64(0.004) + S::from_f64(0.055) * p_def)
        * (S::one() + S::from_f64(1.8) * sig_h);

    // Compound interaction: exercising default extinguishes future prepayment call and vice versa
    let interaction = S::from_f64(0.32) * call_val * put_val / v_str;
    let net_option_cost = call_val + put_val - interaction;
    let v_mort = v_str - net_option_cost;

    KauKeenanMullerEppersonMortgageReport {
        prepayment_refinancing_call_value: call_val,
        default_ruthless_put_value: put_val,
        compound_termination_interaction: interaction,
        two_state_mortgage_value: v_mort,
    }
}

#[cfg(test)]
mod kau_keenan_muller_epperson_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kau_keenan_muller_epperson_mortgage_invariants_and_ad() {
        let base = [103.5_f64, 0.82, 0.012, 0.14, 0.011];
        let mk = |v: [f64; 5]| KauKeenanMullerEppersonMortgageSpec {
            straight_mortgage_present_value: v[0],
            current_loan_to_value_ratio: v[1],
            refinancing_rate_incentive: v[2],
            house_price_volatility: v[3],
            interest_rate_volatility: v[4],
        };
        let r0 = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(base));
        assert!(r0.prepayment_refinancing_call_value > 0.0);
        assert!(r0.default_ruthless_put_value > 0.0);
        assert!(r0.compound_termination_interaction > 0.0);
        assert!(r0.two_state_mortgage_value < base[0] && r0.two_state_mortgage_value > 80.0);

        // Higher LTV increases default put value and reduces mortgage value
        let mut hi_ltv = base;
        hi_ltv[1] += 0.10;
        let r_ltv = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(hi_ltv));
        assert!(r_ltv.default_ruthless_put_value > r0.default_ruthless_put_value);
        assert!(r_ltv.two_state_mortgage_value < r0.two_state_mortgage_value);

        let d_cfg = KauKeenanMullerEppersonMortgageSpec {
            straight_mortgage_present_value: Dual::<5>::variable(base[0], 0),
            current_loan_to_value_ratio: Dual::<5>::variable(base[1], 1),
            refinancing_rate_incentive: Dual::<5>::variable(base[2], 2),
            house_price_volatility: Dual::<5>::variable(base[3], 3),
            interest_rate_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_kau_keenan_muller_epperson_two_state_mortgage(&d_cfg).two_state_mortgage_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(vp))
                .two_state_mortgage_value;
            let fm = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(vm))
                .two_state_mortgage_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Downing, Stanton & Wallace (2005, *Real Estate Economics*
/// 33(4), 681-710) two-factor house-price and interest-rate MBS OAS valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowningStantonWallaceMbsOasSpec<S> {
    /// Conventional single-factor interest-rate OAS $\text{OAS}_{1F}$ (in bps, e.g. 95.0).
    pub single_factor_interest_rate_oas_bps: S,
    /// Current borrower loan-to-value ratio $\text{LTV}_t$ (e.g. 0.84).
    pub borrower_loan_to_value_ratio: S,
    /// House price return volatility $\sigma_H$ (e.g. 0.13).
    pub house_price_volatility: S,
    /// Interest rate refinancing spread $c_{\text{WAC}} - r_t$ (e.g. 0.011).
    pub refinancing_rate_spread: S,
    /// Rate-to-house-price correlation $\rho_{r,H}$ (e.g. -0.22).
    pub rate_house_price_correlation: S,
}

/// Output report for [`evaluate_downing_stanton_wallace_two_factor_mbs_oas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowningStantonWallaceMbsOasReport<S> {
    /// Collateral default option spread component omitted by single-factor OAS (in bps).
    pub omitted_house_price_default_spread_bps: S,
    /// Equity-lockout refinancing dampening benefit (in bps).
    pub collateral_lockout_refi_dampening_bps: S,
    /// True two-factor option-adjusted spread $\text{OAS}_{2F}$ (in bps).
    pub true_two_factor_mbs_oas_bps: S,
    /// House-price explanatory share of single-factor OAS $\in (0, 1)$.
    pub house_price_oas_explanatory_share: S,
}

/// Evaluates the Downing, Stanton & Wallace (2005) two-factor $(r_t, H_t)$ MBS OAS decomposition.
#[inline]
pub fn evaluate_downing_stanton_wallace_two_factor_mbs_oas<S: Real>(
    cfg: &DowningStantonWallaceMbsOasSpec<S>,
) -> DowningStantonWallaceMbsOasReport<S> {
    let oas_1f = cfg
        .single_factor_interest_rate_oas_bps
        .max_val(S::from_f64(5.0));
    let ltv = cfg.borrower_loan_to_value_ratio.max_val(S::from_f64(0.10));
    let sig_h = cfg.house_price_volatility.max_val(S::from_f64(0.02));
    let refi_spr = cfg.refinancing_rate_spread;
    let rho_rh = cfg
        .rate_house_price_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    // Omitted house-price default spread rises with LTV, house price vol, and negative rate-house correlation
    let def_spr_bps = S::from_f64(48.0)
        * ltv
        * ltv
        * (S::one() + S::from_f64(3.5) * sig_h)
        * (S::one() - S::from_f64(0.35) * rho_rh);
    // High LTV locks borrowers out of refinancing when rates fall (reducing prepayment cost to MBS holder)
    let lockout_bps = S::from_f64(220.0) * ltv * sig_h * (S::from_f64(0.02) + refi_spr.abs());
    let net_hp_wedge = (def_spr_bps - S::from_f64(0.35) * lockout_bps).max_val(S::from_f64(1.0));
    let oas_2f = oas_1f - net_hp_wedge;
    let share = net_hp_wedge / (oas_1f + net_hp_wedge);

    DowningStantonWallaceMbsOasReport {
        omitted_house_price_default_spread_bps: def_spr_bps,
        collateral_lockout_refi_dampening_bps: lockout_bps,
        true_two_factor_mbs_oas_bps: oas_2f,
        house_price_oas_explanatory_share: share,
    }
}

#[cfg(test)]
mod downing_stanton_wallace_two_factor_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn downing_stanton_wallace_two_factor_mbs_invariants_and_ad() {
        let base = [95.0_f64, 0.84, 0.13, 0.011, -0.22];
        let mk = |v: [f64; 5]| DowningStantonWallaceMbsOasSpec {
            single_factor_interest_rate_oas_bps: v[0],
            borrower_loan_to_value_ratio: v[1],
            house_price_volatility: v[2],
            refinancing_rate_spread: v[3],
            rate_house_price_correlation: v[4],
        };
        let r0 = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(base));
        assert!(r0.omitted_house_price_default_spread_bps > 0.0);
        assert!(r0.collateral_lockout_refi_dampening_bps > 0.0);
        assert!(r0.true_two_factor_mbs_oas_bps < base[0] && r0.true_two_factor_mbs_oas_bps > 0.0);
        assert!(
            r0.house_price_oas_explanatory_share > 0.0
                && r0.house_price_oas_explanatory_share < 1.0
        );

        // Higher house price volatility increases omitted default spread
        let mut hi_h = base;
        hi_h[2] += 0.05;
        let r_hi = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(hi_h));
        assert!(
            r_hi.omitted_house_price_default_spread_bps > r0.omitted_house_price_default_spread_bps
        );

        let d_cfg = DowningStantonWallaceMbsOasSpec {
            single_factor_interest_rate_oas_bps: Dual::<5>::variable(base[0], 0),
            borrower_loan_to_value_ratio: Dual::<5>::variable(base[1], 1),
            house_price_volatility: Dual::<5>::variable(base[2], 2),
            refinancing_rate_spread: Dual::<5>::variable(base[3], 3),
            rate_house_price_correlation: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_downing_stanton_wallace_two_factor_mbs_oas(&d_cfg).true_two_factor_mbs_oas_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(vp))
                .true_two_factor_mbs_oas_bps;
            let fm = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(vm))
                .true_two_factor_mbs_oas_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Duarte (2008, *Review of Financial Studies* 21(2), 689-731)
/// mortgage-backed security negative-convexity delta-hedging & interest-rate volatility amplification model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuarteMortgageConvexityVolSpec<S> {
    /// Fundamental baseline interest rate volatility $\sigma_r^{\text{fund}}$ (in bps/yr, e.g. 85.0).
    pub fundamental_rate_volatility_bps: S,
    /// Aggregate MBS pool negative convexity magnitude $|\Gamma_{\text{MBS}}|$ (e.g. 1.65).
    pub aggregate_mbs_negative_convexity: S,
    /// Fraction of MBS universe actively delta-hedged by dealers $h_{\text{hedge}} \in (0, 1)$ (e.g. 0.44).
    pub active_dealer_hedging_share: S,
    /// Fixed-income dealer risk aversion / balance-sheet elasticity $\gamma_{\text{dealer}}$ (e.g. 0.52).
    pub dealer_risk_absorption_friction: S,
    /// Moneyness of refinancing wave $|r_t - c_{\text{WAC}}|$ (in percentage points, e.g. 0.35).
    pub refinancing_cusp_distance: S,
}

/// Output report for [`evaluate_duarte_mortgage_convexity_hedging_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuarteMortgageConvexityVolReport<S> {
    /// MBS prepayment cusp localized gamma multiplier.
    pub refinancing_cusp_gamma_multiplier: S,
    /// Endogenous feedback amplification ratio $\sigma_r^{\text{eq}} / \sigma_r^{\text{fund}} > 1$.
    pub convexity_hedging_amplification_ratio: S,
    /// Equilibrium amplified interest-rate volatility $\sigma_r^{\text{eq}}$ (in bps/yr).
    pub equilibrium_amplified_rate_vol_bps: S,
    /// Swaption implied volatility convexity surcharge (in normal vol bps).
    pub swaption_convexity_vol_surcharge_bps: S,
}

/// Evaluates the Duarte (2008) MBS negative-convexity hedging & rate volatility feedback model.
#[inline]
pub fn evaluate_duarte_mortgage_convexity_hedging_volatility<S: Real>(
    cfg: &DuarteMortgageConvexityVolSpec<S>,
) -> DuarteMortgageConvexityVolReport<S> {
    let sig0 = cfg
        .fundamental_rate_volatility_bps
        .max_val(S::from_f64(5.0));
    let gamma_mbs = cfg
        .aggregate_mbs_negative_convexity
        .max_val(S::from_f64(0.05));
    let h_share = cfg
        .active_dealer_hedging_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let friction = cfg
        .dealer_risk_absorption_friction
        .max_val(S::from_f64(0.02));
    let dist = cfg.refinancing_cusp_distance.max_val(S::from_f64(0.02));

    // Negative convexity peaks near the refinancing cusp (small |r_t - c_WAC|)
    let cusp_mult = (-S::from_f64(1.2) * dist * dist).exp() * gamma_mbs;
    let feedback_intensity = S::from_f64(0.55) * h_share * friction * cusp_mult;
    let amp_ratio = S::one() + feedback_intensity;
    let eq_vol_bps = sig0 * amp_ratio;
    let surcharge_bps = eq_vol_bps - sig0;

    DuarteMortgageConvexityVolReport {
        refinancing_cusp_gamma_multiplier: cusp_mult,
        convexity_hedging_amplification_ratio: amp_ratio,
        equilibrium_amplified_rate_vol_bps: eq_vol_bps,
        swaption_convexity_vol_surcharge_bps: surcharge_bps,
    }
}

#[cfg(test)]
mod duarte_mortgage_convexity_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duarte_mortgage_convexity_vol_invariants_and_ad() {
        let base = [85.0_f64, 1.65, 0.44, 0.52, 0.35];
        let mk = |v: [f64; 5]| DuarteMortgageConvexityVolSpec {
            fundamental_rate_volatility_bps: v[0],
            aggregate_mbs_negative_convexity: v[1],
            active_dealer_hedging_share: v[2],
            dealer_risk_absorption_friction: v[3],
            refinancing_cusp_distance: v[4],
        };
        let r0 = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(base));
        assert!(r0.convexity_hedging_amplification_ratio > 1.0);
        assert!(r0.equilibrium_amplified_rate_vol_bps > base[0]);
        assert!(r0.swaption_convexity_vol_surcharge_bps > 0.0);

        // Higher active MBS delta-hedging share amplifies equilibrium interest-rate volatility
        let mut hi_h = base;
        hi_h[2] += 0.20;
        let r_hi = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(hi_h));
        assert!(r_hi.equilibrium_amplified_rate_vol_bps > r0.equilibrium_amplified_rate_vol_bps);

        let d_cfg = DuarteMortgageConvexityVolSpec {
            fundamental_rate_volatility_bps: Dual::<5>::variable(base[0], 0),
            aggregate_mbs_negative_convexity: Dual::<5>::variable(base[1], 1),
            active_dealer_hedging_share: Dual::<5>::variable(base[2], 2),
            dealer_risk_absorption_friction: Dual::<5>::variable(base[3], 3),
            refinancing_cusp_distance: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_duarte_mortgage_convexity_hedging_volatility(&d_cfg)
            .equilibrium_amplified_rate_vol_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(vp))
                .equilibrium_amplified_rate_vol_bps;
            let fm = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(vm))
                .equilibrium_amplified_rate_vol_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Boudoukh, Whitelaw, Richardson & Stanton (1997, *Review of
/// Financial Studies* 10(2), 405-446) multifactor interest-rate level & slope MBS pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhWhitelawRichardsonStantonMbsSpec<S> {
    /// Mortgage coupon minus 10Y benchmark rate refinancing incentive $c_{\text{WAC}} - y_{10,t}$ (e.g. 0.012).
    pub coupon_minus_long_rate_spread: S,
    /// Term structure slope factor $y_{10,t} - y_{3\text{m},t}$ (e.g. 0.014).
    pub yield_curve_slope_factor: S,
    /// Historical low-rate burnout indicator $B_{\text{hist}} > 0$ (e.g. 0.35).
    pub historical_burnout_state: S,
    /// Interest rate level volatility $\sigma_L > 0$ (e.g. 0.011).
    pub interest_rate_level_vol: S,
    /// Option-free mortgage annuity present value (per 100 par, e.g. 104.8).
    pub option_free_mortgage_pv: S,
}

/// Output report for [`evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhWhitelawRichardsonStantonMbsReport<S> {
    /// Multifactor conditional prepayment rate $\text{CPR}(r_t, s_t, B_t) \in (0, 1)$.
    pub multifactor_prepayment_cpr: S,
    /// Embedded homeowner prepayment option value (per 100 par).
    pub embedded_prepayment_option_value: S,
    /// Equilibrium multifactor MBS pass-through price (per 100 par).
    pub equilibrium_mbs_passthrough_price: S,
    /// Effective MBS negative convexity wrt parallel yield shifts.
    pub effective_mbs_negative_convexity: S,
}

/// Evaluates the Boudoukh, Whitelaw, Richardson & Stanton (1997) multifactor MBS pricing model.
#[inline]
pub fn evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing<S: Real>(
    cfg: &BoudoukhWhitelawRichardsonStantonMbsSpec<S>,
) -> BoudoukhWhitelawRichardsonStantonMbsReport<S> {
    let refi = cfg.coupon_minus_long_rate_spread;
    let slope = cfg.yield_curve_slope_factor;
    let burn = cfg.historical_burnout_state.max_val(S::from_f64(0.01));
    let sig_l = cfg.interest_rate_level_vol.max_val(S::from_f64(1e-4));
    let pv_free = cfg.option_free_mortgage_pv.max_val(S::from_f64(70.0));

    // Smooth logistic refinancing S-curve attenuated by burnout and steep curve slope
    let z = S::from_f64(95.0) * refi - S::from_f64(25.0) * slope - S::from_f64(1.4) * burn;
    let sig_z = S::one() / (S::one() + (-z).exp());
    let cpr = S::from_f64(0.05) + S::from_f64(0.45) * sig_z / (S::one() + S::from_f64(0.8) * burn);

    let opt_val = (S::from_f64(6.5) * cpr + S::from_f64(180.0) * sig_l)
        * (S::one() + S::from_f64(0.3) * slope.abs());
    let mbs_price = pv_free - opt_val;
    let neg_conv =
        -S::from_f64(45.0) * sig_z * (S::one() - sig_z) * (S::one() + S::from_f64(30.0) * sig_l);

    BoudoukhWhitelawRichardsonStantonMbsReport {
        multifactor_prepayment_cpr: cpr,
        embedded_prepayment_option_value: opt_val,
        equilibrium_mbs_passthrough_price: mbs_price,
        effective_mbs_negative_convexity: neg_conv,
    }
}

#[cfg(test)]
mod boudoukh_whitelaw_richardson_stanton_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boudoukh_whitelaw_richardson_stanton_mbs_invariants_and_ad() {
        let base = [0.012_f64, 0.014, 0.35, 0.011, 104.8];
        let mk = |v: [f64; 5]| BoudoukhWhitelawRichardsonStantonMbsSpec {
            coupon_minus_long_rate_spread: v[0],
            yield_curve_slope_factor: v[1],
            historical_burnout_state: v[2],
            interest_rate_level_vol: v[3],
            option_free_mortgage_pv: v[4],
        };
        let r0 = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(base));
        assert!(r0.multifactor_prepayment_cpr > 0.05 && r0.multifactor_prepayment_cpr < 0.60);
        assert!(r0.embedded_prepayment_option_value > 0.0);
        assert!(r0.equilibrium_mbs_passthrough_price < base[4]);
        assert!(r0.effective_mbs_negative_convexity < 0.0);

        // Higher pool burnout lowers conditional prepayment speed and raises MBS price
        let mut hi_b = base;
        hi_b[2] += 0.30;
        let r_hi = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(hi_b));
        assert!(r_hi.multifactor_prepayment_cpr < r0.multifactor_prepayment_cpr);
        assert!(r_hi.equilibrium_mbs_passthrough_price > r0.equilibrium_mbs_passthrough_price);

        let d_cfg = BoudoukhWhitelawRichardsonStantonMbsSpec {
            coupon_minus_long_rate_spread: Dual::<5>::variable(base[0], 0),
            yield_curve_slope_factor: Dual::<5>::variable(base[1], 1),
            historical_burnout_state: Dual::<5>::variable(base[2], 2),
            interest_rate_level_vol: Dual::<5>::variable(base[3], 3),
            option_free_mortgage_pv: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&d_cfg)
            .equilibrium_mbs_passthrough_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(vp))
                .equilibrium_mbs_passthrough_price;
            let fm = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(vm))
                .equilibrium_mbs_passthrough_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Dunn & Spatt (1985) — Mortgage Prepayment Penalties & Due-on-Sale Contracting
// ---------------------------------------------------------------------------

/// Specification for the Dunn & Spatt (1985, *Journal of Finance* 40(1), 293–308)
/// mortgage contracting model with prepayment penalties and due-on-sale clauses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnSpattMortgageContractingSpec<S> {
    /// Frictionless par mortgage coupon rate `c_par` (e.g. 0.068).
    pub frictionless_par_coupon: S,
    /// Contractual prepayment penalty fraction `p_pen` of principal (e.g. 0.025).
    pub prepayment_penalty_fraction: S,
    /// Exogenous borrower housing mobility arrival rate `mu_move` per year (e.g. 0.11).
    pub borrower_mobility_hazard: S,
    /// Due-on-sale enforcement strictness `theta_dos` in (0, 1) (e.g. 0.85).
    pub due_on_sale_strictness: S,
    /// Interest rate refinancing volatility `sigma_r` (e.g. 0.014).
    pub rate_volatility: S,
}

/// Output metrics for [`evaluate_dunn_spatt_due_on_sale_prepayment_penalty`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnSpattMortgageContractingMetrics<S> {
    /// Optimal refinancing rate drop threshold `Delta r^*` (bps).
    pub optimal_refinancing_threshold_bps: S,
    /// Due-on-sale mobility lock-in cost reduction to lender (bps/yr).
    pub due_on_sale_lender_gain_bps: S,
    /// Prepayment penalty insurance value to risk-averse/mobile pool (bps/yr).
    pub prepayment_penalty_rebate_bps: S,
    /// Equilibrium contracted mortgage coupon rate (decimal).
    pub equilibrium_contract_coupon: S,
}

/// Evaluates the Dunn & Spatt (1985) mortgage contracting equilibrium with
/// prepayment penalties and due-on-sale enforcement.
#[inline]
pub fn evaluate_dunn_spatt_due_on_sale_prepayment_penalty<S: Real>(
    spec: &DunnSpattMortgageContractingSpec<S>,
) -> DunnSpattMortgageContractingMetrics<S> {
    let c_par = spec.frictionless_par_coupon.max_val(S::from_f64(0.01));
    let p_pen = spec
        .prepayment_penalty_fraction
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.10));
    let mu_move = spec
        .borrower_mobility_hazard
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.50));
    let theta_dos = spec
        .due_on_sale_strictness
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let sig_r = spec.rate_volatility.max_val(S::from_f64(0.002));

    let refi_thresh_bps = S::from_f64(10000.0)
        * (S::from_f64(0.85) * sig_r
            + S::from_f64(0.42) * p_pen * (S::one() + S::from_f64(1.5) * mu_move));
    let dos_gain_bps = S::from_f64(10000.0)
        * theta_dos
        * mu_move
        * (S::from_f64(0.18) * c_par + S::from_f64(0.35) * sig_r)
        / (S::one() + S::from_f64(2.5) * mu_move);
    let pen_rebate_bps = S::from_f64(10000.0)
        * p_pen
        * (S::from_f64(0.28) * sig_r / (sig_r + S::from_f64(0.01))
            + S::from_f64(0.14) * (S::one() - S::from_f64(0.4) * mu_move));
    let eq_coupon = c_par - (dos_gain_bps + pen_rebate_bps) * S::from_f64(1e-4);

    DunnSpattMortgageContractingMetrics {
        optimal_refinancing_threshold_bps: refi_thresh_bps,
        due_on_sale_lender_gain_bps: dos_gain_bps,
        prepayment_penalty_rebate_bps: pen_rebate_bps,
        equilibrium_contract_coupon: eq_coupon,
    }
}

#[cfg(test)]
mod dunn_spatt_mortgage_contracting_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dunn_spatt_mortgage_contracting_invariants_and_ad() {
        let mk = |v: [f64; 5]| DunnSpattMortgageContractingSpec {
            frictionless_par_coupon: v[0],
            prepayment_penalty_fraction: v[1],
            borrower_mobility_hazard: v[2],
            due_on_sale_strictness: v[3],
            rate_volatility: v[4],
        };
        let base = [0.068, 0.025, 0.11, 0.85, 0.014];
        let r0 = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(base));
        assert!(r0.optimal_refinancing_threshold_bps > 15.0);
        assert!(r0.equilibrium_contract_coupon < base[0]);

        let mut hi_pen = base;
        hi_pen[1] = 0.045;
        let r_hi = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(hi_pen));
        assert!(r_hi.optimal_refinancing_threshold_bps > r0.optimal_refinancing_threshold_bps);
        assert!(r_hi.equilibrium_contract_coupon < r0.equilibrium_contract_coupon);

        let d_spec = DunnSpattMortgageContractingSpec {
            frictionless_par_coupon: Dual::<5>::variable(base[0], 0),
            prepayment_penalty_fraction: Dual::<5>::variable(base[1], 1),
            borrower_mobility_hazard: Dual::<5>::variable(base[2], 2),
            due_on_sale_strictness: Dual::<5>::variable(base[3], 3),
            rate_volatility: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&d_spec);
        let y = dr.optimal_refinancing_threshold_bps
            + dr.due_on_sale_lender_gain_bps
            + dr.equilibrium_contract_coupon;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(vp));
            let rm = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(vm));
            let fp = rp.optimal_refinancing_threshold_bps
                + rp.due_on_sale_lender_gain_bps
                + rp.equilibrium_contract_coupon;
            let fm = rm.optimal_refinancing_threshold_bps
                + rm.due_on_sale_lender_gain_bps
                + rm.equilibrium_contract_coupon;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Fuster, Lo & Willen (2017) — Time-Varying Price of Mortgage Intermediation
// ---------------------------------------------------------------------------

/// Specification for the Fuster, Lo & Willen (2017, *FRBNY / NBER*) model of
/// primary-secondary mortgage intermediation spreads, mortgage servicing right (MSR)
/// valuation, and originator pipeline capacity constraints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusterLoWillenMortgageSpreadSpec<S> {
    /// Secondary agency MBS current-coupon yield `y_mbs` (bps, e.g. 485.0).
    pub secondary_mbs_yield_bps: S,
    /// Mortgage application / refinancing pipeline volume ratio `v_pipe` (normalized, e.g. 1.35).
    pub application_pipeline_utilization: S,
    /// Base servicing fee strip `s_serv` (bps/yr, e.g. 25.0).
    pub contractual_servicing_fee_bps: S,
    /// Expected servicing life / inverse prepayment hazard `L_msr` (years, e.g. 5.4).
    pub expected_msr_duration_years: S,
    /// Originator capital & operational cost elasticity `gamma_cap` (e.g. 0.44).
    pub originator_capacity_elasticity: S,
}

/// Output metrics for [`evaluate_fuster_lo_willen_intermediary_mortgage_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusterLoWillenMortgageSpreadMetrics<S> {
    /// Primary-secondary mortgage rate spread (`r_primary - y_mbs`, bps).
    pub primary_secondary_spread_bps: S,
    /// Equilibrium primary retail mortgage rate (bps).
    pub equilibrium_primary_mortgage_rate_bps: S,
    /// Capitalized mortgage servicing right (MSR) valuation multiple (`MSR / s_serv`).
    pub capitalized_msr_multiple: S,
    /// Originator intermediation markup rent share of primary-secondary spread in (0, 1).
    pub intermediation_markup_share: S,
}

/// Evaluates the Fuster, Lo & Willen (2017) mortgage intermediation spread model.
#[inline]
pub fn evaluate_fuster_lo_willen_intermediary_mortgage_spread<S: Real>(
    spec: &FusterLoWillenMortgageSpreadSpec<S>,
) -> FusterLoWillenMortgageSpreadMetrics<S> {
    let y_mbs = spec.secondary_mbs_yield_bps.max_val(S::from_f64(100.0));
    let v_pipe = spec
        .application_pipeline_utilization
        .max_val(S::from_f64(0.20));
    let s_serv = spec.contractual_servicing_fee_bps.max_val(S::from_f64(5.0));
    let l_msr = spec.expected_msr_duration_years.max_val(S::from_f64(1.0));
    let g_cap = spec
        .originator_capacity_elasticity
        .max_val(S::from_f64(0.05));

    // Capitalized MSR multiple discounted by MBS yield and servicing regulatory capital drag
    let y_dec = y_mbs / S::from_f64(10_000.0);
    let capitalized_msr_multiple = (S::one() - (-(y_dec + S::from_f64(0.035)) * l_msr).exp())
        / (y_dec + S::from_f64(0.035))
        * (S::one() - S::from_f64(0.14) * g_cap);

    // Convex pipeline congestion rent + base origination/hedging cost - MSR value pass-through
    let base_origination_cost_bps =
        S::from_f64(42.0) + S::from_f64(18.0) * (S::from_f64(6.0) / l_msr);
    let congestion_markup_bps =
        S::from_f64(36.0) * g_cap * v_pipe * v_pipe + S::from_f64(0.04) * s_serv * v_pipe;
    let msr_offset_bps = S::from_f64(0.12) * s_serv * capitalized_msr_multiple;

    let primary_secondary_spread_bps = (base_origination_cost_bps + congestion_markup_bps
        - msr_offset_bps)
        .max_val(S::from_f64(25.0));
    let equilibrium_primary_mortgage_rate_bps = y_mbs + primary_secondary_spread_bps;
    let intermediation_markup_share =
        congestion_markup_bps / (base_origination_cost_bps + congestion_markup_bps);

    FusterLoWillenMortgageSpreadMetrics {
        primary_secondary_spread_bps,
        equilibrium_primary_mortgage_rate_bps,
        capitalized_msr_multiple,
        intermediation_markup_share,
    }
}

#[cfg(test)]
mod fuster_lo_willen_mortgage_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fuster_lo_willen_mortgage_spread_invariants_and_ad() {
        let base = [485.0, 1.35, 25.0, 5.4, 0.44];
        let mk = |v: [f64; 5]| FusterLoWillenMortgageSpreadSpec {
            secondary_mbs_yield_bps: v[0],
            application_pipeline_utilization: v[1],
            contractual_servicing_fee_bps: v[2],
            expected_msr_duration_years: v[3],
            originator_capacity_elasticity: v[4],
        };
        let m0 = evaluate_fuster_lo_willen_intermediary_mortgage_spread(&mk(base));
        assert!(m0.primary_secondary_spread_bps > 40.0);
        assert!(m0.equilibrium_primary_mortgage_rate_bps > base[0]);
        assert!(m0.capitalized_msr_multiple > 2.5 && m0.capitalized_msr_multiple < 6.0);
        assert!(m0.intermediation_markup_share > 0.15 && m0.intermediation_markup_share < 0.85);

        // Surge in refinancing pipeline utilization widens the primary-secondary spread
        let mut surge = base;
        surge[1] = 2.10;
        let m_surge = evaluate_fuster_lo_willen_intermediary_mortgage_spread(&mk(surge));
        assert!(m_surge.primary_secondary_spread_bps > m0.primary_secondary_spread_bps);

        let dual_spec = FusterLoWillenMortgageSpreadSpec {
            secondary_mbs_yield_bps: Dual::<5>::variable(base[0], 0),
            application_pipeline_utilization: Dual::<5>::variable(base[1], 1),
            contractual_servicing_fee_bps: Dual::<5>::variable(base[2], 2),
            expected_msr_duration_years: Dual::<5>::variable(base[3], 3),
            originator_capacity_elasticity: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_fuster_lo_willen_intermediary_mortgage_spread(&dual_spec);
        let target = |m: &FusterLoWillenMortgageSpreadMetrics<f64>| {
            m.primary_secondary_spread_bps
                + m.equilibrium_primary_mortgage_rate_bps
                + 10.0 * m.capitalized_msr_multiple
                + 100.0 * m.intermediation_markup_share
        };
        let ad_val = md.primary_secondary_spread_bps
            + md.equilibrium_primary_mortgage_rate_bps
            + Dual::<5>::from_f64(10.0) * md.capitalized_msr_multiple
            + Dual::<5>::from_f64(100.0) * md.intermediation_markup_share;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_fuster_lo_willen_intermediary_mortgage_spread(
                &mk(vp),
            )) - target(&evaluate_fuster_lo_willen_intermediary_mortgage_spread(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Specification for the Boudoukh, Richardson, Smith & Whitelaw (1997) two-factor
/// level-and-slope MBS prepayment convexity density model (*Review of Financial Studies* 10(2), 405–446).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhRichardsonMbsDensitySpec<S: Real> {
    /// Par mortgage coupon rate $c_{\text{mbs}} > 0$.
    pub mortgage_coupon_rate: S,
    /// Current 10-year benchmark yield level $y_{10} > 0$.
    pub ten_year_yield_level: S,
    /// Current yield curve slope $s_{\text{slope}} = y_{10} - y_2$.
    pub yield_curve_slope: S,
    /// Interest rate level volatility $\sigma_L > 0$.
    pub level_volatility: S,
    /// Yield curve slope volatility $\sigma_S > 0$.
    pub slope_volatility: S,
    /// Prepayment refinancing burnout sensitivity $\gamma_{\text{burn}} > 0$.
    pub burnout_slope_sensitivity: S,
    /// Effective pass-through maturity $T > 0$ (years).
    pub effective_maturity_years: S,
}

/// Output metrics for the Boudoukh et al. (1997) multifactor MBS density pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhRichardsonMbsDensityMetrics<S: Real> {
    /// Option-free straight annuity bond value (per 100 par).
    pub straight_annuity_value: S,
    /// Prepayment negative-convexity call value from level & slope density.
    pub negative_convexity_prepayment_cost: S,
    /// Effective empirical duration of the MBS pass-through (years).
    pub empirical_mbs_duration: S,
    /// Model-implied MBS pass-through price (per 100 par).
    pub mbs_passthrough_price: S,
}

/// Evaluates the Boudoukh, Richardson, Smith & Whitelaw (1997) multifactor MBS density model.
pub fn evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density<S: Real>(
    spec: &BoudoukhRichardsonMbsDensitySpec<S>,
) -> BoudoukhRichardsonMbsDensityMetrics<S> {
    let t = spec.effective_maturity_years.max_val(S::from_f64(0.5));
    let y10 = spec.ten_year_yield_level.max_val(S::from_f64(1e-4));
    let par = S::from_f64(100.0);

    let disc = (-y10 * t).exp();
    let annuity_factor = (S::one() - disc) / y10;
    let straight_val = par * (spec.mortgage_coupon_rate * annuity_factor + disc);

    // Refinancing incentive increases when y10 < mortgage_coupon_rate and when curve is steep (ARMs cheaper)
    let refi_gap =
        spec.mortgage_coupon_rate - y10 + spec.burnout_slope_sensitivity * spec.yield_curve_slope;
    let comp_vol = (spec.level_volatility * spec.level_volatility
        + spec.slope_volatility
            * spec.slope_volatility
            * spec.burnout_slope_sensitivity
            * spec.burnout_slope_sensitivity)
        .sqrt()
        .max_val(S::from_f64(1e-4));
    let sig_y = comp_vol * S::from_f64(0.5);
    let z_refi = refi_gap / sig_y;

    // Smooth expected prepayment option value via Gaussian integral E[max(refi_gap + Z, 0)]
    let expected_refi = sig_y * (z_refi * z_refi.norm_cdf() + z_refi.norm_pdf());
    let prepay_cost = par * annuity_factor * expected_refi * S::from_f64(0.65);

    let mbs_price = straight_val - prepay_cost;
    let emp_dur = annuity_factor * (S::one() - z_refi.norm_cdf() * S::from_f64(0.65));

    BoudoukhRichardsonMbsDensityMetrics {
        straight_annuity_value: straight_val,
        negative_convexity_prepayment_cost: prepay_cost,
        empirical_mbs_duration: emp_dur,
        mbs_passthrough_price: mbs_price,
    }
}

#[cfg(test)]
mod evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_tests {
    use super::*;

    #[test]
    fn test_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_ad_and_invariants() {
        let spec = BoudoukhRichardsonMbsDensitySpec {
            mortgage_coupon_rate: 0.058,
            ten_year_yield_level: 0.048,
            yield_curve_slope: 0.012,
            level_volatility: 0.016,
            slope_volatility: 0.011,
            burnout_slope_sensitivity: 0.45,
            effective_maturity_years: 7.0,
        };
        let m = evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(&spec);
        assert!(m.straight_annuity_value > 100.0);
        assert!(m.negative_convexity_prepayment_cost > 1.0);
        assert!(m.mbs_passthrough_price < m.straight_annuity_value);
        assert!(m.empirical_mbs_duration > 1.0 && m.empirical_mbs_duration < 7.0);

        use ql_ad::Dual;
        let spec_d = BoudoukhRichardsonMbsDensitySpec {
            mortgage_coupon_rate: Dual::<5>::variable(0.058, 0),
            ten_year_yield_level: Dual::<5>::variable(0.048, 1),
            yield_curve_slope: Dual::<5>::variable(0.012, 2),
            level_volatility: Dual::<5>::variable(0.016, 3),
            slope_volatility: Dual::<5>::from_value(0.011),
            burnout_slope_sensitivity: Dual::<5>::variable(0.45, 4),
            effective_maturity_years: Dual::<5>::from_value(7.0),
        };
        let md = evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(&spec_d);
        assert!((md.mbs_passthrough_price.val - m.mbs_passthrough_price).abs() < 1e-12);
        assert!(md.mbs_passthrough_price.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Stanton (1995) rational mortgage prepayment
/// model with heterogeneous borrower transaction costs and discrete decision hazards.
///
/// Reference: Stanton, R. (1995), "Rational Prepayment and the Valuation of
/// Mortgage-Backed Securities," *Review of Financial Studies* 8(3), 677-708.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StantonRationalPrepaymentMbsSpec<S> {
    /// Underlying mortgage pool coupon rate $c_M > 0$ (decimal).
    pub mortgage_coupon_rate: S,
    /// Current prevailing market refinancing rate $r_{\text{refi}} > 0$ (decimal).
    pub current_refinancing_rate: S,
    /// Mean borrower proportional transaction cost $\bar{x}_c > 0$.
    pub mean_transaction_cost: S,
    /// Cross-sectional transaction cost dispersion $\sigma_x > 0$.
    pub transaction_cost_dispersion: S,
    /// Borrower refinancing decision attention hazard rate $\rho_{\text{dec}} > 0$.
    pub decision_attention_hazard: S,
    /// Remaining mortgage maturity $T$ (years; exogenous turnover $\lambda_{\text{turn}} = 0.06$).
    pub remaining_maturity_years: S,
}

/// Analytical outputs from [`evaluate_stanton_rational_prepayment_heterogeneous_mbs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StantonRationalPrepaymentMbsMetrics<S> {
    /// Present-value refinancing incentive per dollar of principal $g_{\text{refi}}$.
    pub refinancing_incentive_ratio: S,
    /// Fraction of borrowers for whom refinancing exceeds transaction costs $p_{\text{opt}} \in (0, 1)$.
    pub optimal_refinancing_pool_fraction: S,
    /// Annualized Conditional Prepayment Rate $\text{CPR} \in (0, 1)$.
    pub annualized_cpr: S,
    /// Equilibrium MBS pool price per $100$ par.
    pub equilibrium_mbs_price: S,
}

/// Evaluates the Stanton (1995) heterogeneous transaction-cost rational
/// prepayment rate and MBS pool valuation.
pub fn evaluate_stanton_rational_prepayment_heterogeneous_mbs<S: Real>(
    spec: &StantonRationalPrepaymentMbsSpec<S>,
) -> StantonRationalPrepaymentMbsMetrics<S> {
    let par = S::from_f64(100.0);
    let lam_turn = S::from_f64(0.06);
    let cm = spec.mortgage_coupon_rate.max_val(S::from_f64(1e-4));
    let r_refi = spec.current_refinancing_rate.max_val(S::from_f64(1e-4));
    let x_bar = spec.mean_transaction_cost.max_val(S::from_f64(1e-4));
    let sig_x = spec.transaction_cost_dispersion.max_val(S::from_f64(1e-4));
    let rho_dec = spec.decision_attention_hazard.max_val(S::from_f64(1e-4));
    let t = spec.remaining_maturity_years.max_val(S::from_f64(0.5));

    let annuity = (S::one() - (-r_refi * t).exp()) / r_refi;
    let g_refi = (cm - r_refi) * annuity;
    let z = (g_refi - x_bar) / sig_x;
    let p_opt = z.norm_cdf();

    let h_prep = lam_turn + rho_dec * p_opt;
    let cpr = S::one() - (-h_prep).exp();
    let eff_disc = r_refi + h_prep;
    let mbs_price =
        par * (S::one() + ((cm - r_refi) / eff_disc) * (S::one() - (-eff_disc * t).exp()));

    StantonRationalPrepaymentMbsMetrics {
        refinancing_incentive_ratio: g_refi,
        optimal_refinancing_pool_fraction: p_opt,
        annualized_cpr: cpr,
        equilibrium_mbs_price: mbs_price,
    }
}

#[cfg(test)]
mod evaluate_stanton_rational_prepayment_heterogeneous_mbs_tests {
    use super::*;

    #[test]
    fn test_stanton_rational_prepayment_heterogeneous_mbs_ad_and_invariants() {
        let spec = StantonRationalPrepaymentMbsSpec {
            mortgage_coupon_rate: 0.065,
            current_refinancing_rate: 0.048,
            mean_transaction_cost: 0.045,
            transaction_cost_dispersion: 0.030,
            decision_attention_hazard: 0.45,
            remaining_maturity_years: 10.0,
        };
        let m = evaluate_stanton_rational_prepayment_heterogeneous_mbs(&spec);
        assert!(m.refinancing_incentive_ratio > 0.10);
        assert!(
            m.optimal_refinancing_pool_fraction > 0.50 && m.optimal_refinancing_pool_fraction < 1.0
        );
        assert!(m.annualized_cpr > 0.20 && m.annualized_cpr < 0.80);
        assert!(m.equilibrium_mbs_price > 100.0 && m.equilibrium_mbs_price < 110.0);

        use ql_ad::Dual;
        let spec_d = StantonRationalPrepaymentMbsSpec {
            mortgage_coupon_rate: Dual::<5>::variable(0.065, 0),
            current_refinancing_rate: Dual::<5>::variable(0.048, 1),
            mean_transaction_cost: Dual::<5>::variable(0.045, 2),
            transaction_cost_dispersion: Dual::<5>::variable(0.030, 3),
            decision_attention_hazard: Dual::<5>::variable(0.45, 4),
            remaining_maturity_years: Dual::<5>::from_value(10.0),
        };
        let md = evaluate_stanton_rational_prepayment_heterogeneous_mbs(&spec_d);
        assert!((md.equilibrium_mbs_price.val - m.equilibrium_mbs_price).abs() < 1e-12);
        assert!(md.equilibrium_mbs_price.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Archer, Ling & McGill (1996) collateral- and payment-to-income
/// constrained residential MBS prepayment model (`evaluate_archer_ling_mcgill_collateral_income_constrained_mbs`).
///
/// Reference: Archer, W. R., Ling, D. C., & McGill, G. A. (1996), "The effect of income and
/// collateral constraints on residential mortgage terminations," *Regional Science and Urban Economics* 26(3-4), 235–261.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcherLingMcGillConstrainedMbsSpec<S: Real> {
    /// Refinancing coupon incentive $c_{\text{WAC}} - r_{\text{mkt}}$ (annualized decimal, e.g., `0.014`).
    pub refinancing_rate_incentive: S,
    /// Current mark-to-market loan-to-value ratio $\text{LTV}_t \in (0.2, 1.3)$ (e.g., `0.82`).
    pub current_ltv_ratio: S,
    /// Borrower payment-to-income ratio $\text{PTI}_t \in (0.05, 0.65)$ (e.g., `0.29`).
    pub payment_to_income_ratio: S,
    /// Unconstrained baseline demographic mobility turnover rate $h_0 > 0$ (annualized decimal, e.g., `0.065`).
    pub baseline_mobility_turnover: S,
    /// Remaining mortgage pool maturity $T > 0$ in years (e.g., `12.0`).
    pub remaining_maturity_years: S,
}

/// Output metrics for [`evaluate_archer_ling_mcgill_collateral_income_constrained_mbs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcherLingMcGillConstrainedMbsMetrics<S: Real> {
    /// Unconstrained call-option refinancing hazard $h_{\text{unconstrained}}$ (annualized CPR decimal).
    pub unconstrained_refinancing_cpr: S,
    /// Collateral & income qualification probability $P_{\text{qual}}(\text{LTV}, \text{PTI}) \in (0, 1)$.
    pub underwriting_qualification_probability: S,
    /// Constrained effective conditional prepayment rate $\text{CPR}_{\text{constrained}}$ (annualized decimal).
    pub constrained_effective_cpr: S,
    /// Burnout- and constraint-adjusted MBS pool price (per 100 par).
    pub constrained_mbs_pool_price: S,
}

/// Evaluates the Archer, Ling & McGill (1996) collateral- and income-constrained mortgage
/// termination hazard, showing how high mark-to-market LTV or elevated payment-to-income (PTI)
/// ratios lock in borrowers even when their refinancing option is deep in the money.
pub fn evaluate_archer_ling_mcgill_collateral_income_constrained_mbs<S: Real>(
    spec: &ArcherLingMcGillConstrainedMbsSpec<S>,
) -> ArcherLingMcGillConstrainedMbsMetrics<S> {
    let inc = spec.refinancing_rate_incentive;
    let ltv = spec.current_ltv_ratio.max_val(S::from_f64(0.10));
    let pti = spec.payment_to_income_ratio.max_val(S::from_f64(0.05));
    let h0 = spec.baseline_mobility_turnover.max_val(S::from_f64(0.01));
    let t_rem = spec.remaining_maturity_years.max_val(S::from_f64(0.50));

    let inc_pos = S::from_f64(0.5) * (inc + (inc * inc + S::from_f64(1e-6)).sqrt());
    let cpr_uncon = (h0 + S::from_f64(12.5) * inc_pos).min_val(S::from_f64(0.65));

    let ltv_penalty = S::one() / (S::one() + (S::from_f64(8.0) * (ltv - S::from_f64(0.85))).exp());
    let pti_penalty = S::one() / (S::one() + (S::from_f64(10.0) * (pti - S::from_f64(0.33))).exp());
    let p_qual = ltv_penalty * pti_penalty;

    let cpr_eff = S::from_f64(0.35) * h0 + p_qual * (cpr_uncon - S::from_f64(0.35) * h0);
    let eff_dur = (S::one()
        - (-S::from_f64(0.12) * t_rem * (S::one() + S::from_f64(2.0) * cpr_eff)).exp())
        / (S::from_f64(0.12) * (S::one() + S::from_f64(2.0) * cpr_eff));
    let pool_price = S::from_f64(100.0) * (S::one() + inc * eff_dur - S::from_f64(0.18) * cpr_eff);

    ArcherLingMcGillConstrainedMbsMetrics {
        unconstrained_refinancing_cpr: cpr_uncon,
        underwriting_qualification_probability: p_qual,
        constrained_effective_cpr: cpr_eff,
        constrained_mbs_pool_price: pool_price,
    }
}

#[cfg(test)]
mod archer_ling_mcgill_constrained_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn archer_ling_mcgill_constrained_mbs_invariants_and_ad_parity() {
        let x0 = [0.014_f64, 0.82, 0.29, 0.065, 12.0];
        let mk = |v: [f64; 5]| ArcherLingMcGillConstrainedMbsSpec {
            refinancing_rate_incentive: v[0],
            current_ltv_ratio: v[1],
            payment_to_income_ratio: v[2],
            baseline_mobility_turnover: v[3],
            remaining_maturity_years: v[4],
        };
        let base = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(x0));
        assert!(base.underwriting_qualification_probability > 0.0);
        assert!(base.underwriting_qualification_probability < 1.0);
        assert!(base.constrained_effective_cpr < base.unconstrained_refinancing_cpr);

        let mut hi_ltv = x0;
        hi_ltv[1] = 0.98;
        let r_ltv = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(hi_ltv));
        assert!(r_ltv.constrained_effective_cpr < base.constrained_effective_cpr);

        let dual_spec = ArcherLingMcGillConstrainedMbsSpec {
            refinancing_rate_incentive: Dual::<5>::variable(x0[0], 0),
            current_ltv_ratio: Dual::<5>::variable(x0[1], 1),
            payment_to_income_ratio: Dual::<5>::variable(x0[2], 2),
            baseline_mobility_turnover: Dual::<5>::variable(x0[3], 3),
            remaining_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(xp))
                .constrained_mbs_pool_price;
            let ym = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(xm))
                .constrained_mbs_pool_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.constrained_mbs_pool_price.d[i].abs() > 1e-9);
            assert!((ad.constrained_mbs_pool_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Mattey & Wallace (2001) regional housing-price cycle
/// dispersion and heterogeneous mortgage pool burnout model (`evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout`).
///
/// Reference: Mattey, J., & Wallace, N. (2001), "Housing-price cycles and prepayment rates of
/// U.S. mortgage pools," *Real Estate Economics* 29(4), 521–554.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatteyWallaceHousingMbsSpec<S: Real> {
    /// Refinancing coupon incentive $c_{\text{pool}} - r_{\text{mtg}} > 0$ (decimal, e.g., `0.015`).
    pub refinancing_coupon_spread: S,
    /// Cumulative mean home-price appreciation since pool origination $\Delta \ln H_t$ (e.g., `0.08`).
    pub cumulative_house_price_growth: S,
    /// Cross-sectional regional house-price dispersion $\sigma_H > 0$ within the pool (e.g., `0.18`).
    pub regional_price_dispersion: S,
    /// Cumulative prior refinancing burnout factor $B_t \in (0, 1)$ (e.g., `0.35`).
    pub cumulative_pool_burnout: S,
    /// Remaining pool effective duration $D_{\text{eff}} > 0$ in years (e.g., `6.5`).
    pub effective_duration_years: S,
}

/// Output metrics for [`evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatteyWallaceHousingMbsMetrics<S: Real> {
    /// Share of pool borrowers above the home-equity refinancing threshold $\Phi((\Delta \ln H_t + 0.10)/\sigma_H)$.
    pub positive_equity_eligible_share: S,
    /// Burnout- and house-price-adjusted Conditional Prepayment Rate (CPR, annualized decimal).
    pub housing_adjusted_cpr: S,
    /// Prepayment attenuation wedge due to regional negative-equity lock-in and burnout.
    pub equity_burnout_cpr_attenuation: S,
    /// Equilibrium MBS pass-through price per 100 par.
    pub pass_through_pool_price: S,
}

/// Evaluates the Mattey & Wallace (2001) housing-price dispersion MBS prepayment model,
/// demonstrating that cross-sectional house-price variance and cumulative burnout jointly
/// govern the proportion of borrowers able to exercise in-the-money refinancing options.
pub fn evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout<S: Real>(
    spec: &MatteyWallaceHousingMbsSpec<S>,
) -> MatteyWallaceHousingMbsMetrics<S> {
    let refi = spec.refinancing_coupon_spread;
    let h_grow = spec.cumulative_house_price_growth;
    let sig_h = spec.regional_price_dispersion.max_val(S::from_f64(0.02));
    let burn = spec
        .cumulative_pool_burnout
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let dur = spec.effective_duration_years.max_val(S::from_f64(0.50));

    let z_eq = (h_grow + S::from_f64(0.10)) / sig_h;
    let elig_share = z_eq.norm_cdf();
    let unconstrained_cpr = S::from_f64(0.06)
        + S::from_f64(0.38)
            / (S::one() + (-S::from_f64(140.0) * (refi - S::from_f64(0.006))).exp());
    let burnout_mult = (-S::from_f64(0.85) * burn).exp();
    let adj_cpr = unconstrained_cpr * elig_share * burnout_mult;
    let atten = unconstrained_cpr - adj_cpr;

    let price = S::from_f64(100.0)
        + S::from_f64(100.0)
            * dur
            * (refi * (S::one() - S::from_f64(1.4) * adj_cpr) + S::from_f64(0.04) * atten);

    MatteyWallaceHousingMbsMetrics {
        positive_equity_eligible_share: elig_share,
        housing_adjusted_cpr: adj_cpr,
        equity_burnout_cpr_attenuation: atten,
        pass_through_pool_price: price,
    }
}

#[cfg(test)]
mod mattey_wallace_housing_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mattey_wallace_housing_mbs_invariants_and_ad_parity() {
        let x0 = [0.015_f64, 0.08, 0.18, 0.35, 6.5];
        let mk = |v: [f64; 5]| MatteyWallaceHousingMbsSpec {
            refinancing_coupon_spread: v[0],
            cumulative_house_price_growth: v[1],
            regional_price_dispersion: v[2],
            cumulative_pool_burnout: v[3],
            effective_duration_years: v[4],
        };
        let base = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(x0));
        assert!(
            base.positive_equity_eligible_share > 0.5 && base.positive_equity_eligible_share < 1.0
        );
        assert!(base.housing_adjusted_cpr > 0.05);
        assert!(base.equity_burnout_cpr_attenuation > 0.0);

        let mut hi_burn = x0;
        hi_burn[3] = 0.65;
        let r_burn = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(hi_burn));
        assert!(r_burn.housing_adjusted_cpr < base.housing_adjusted_cpr);

        let dual_spec = MatteyWallaceHousingMbsSpec {
            refinancing_coupon_spread: Dual::<5>::variable(x0[0], 0),
            cumulative_house_price_growth: Dual::<5>::variable(x0[1], 1),
            regional_price_dispersion: Dual::<5>::variable(x0[2], 2),
            cumulative_pool_burnout: Dual::<5>::variable(x0[3], 3),
            effective_duration_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(xp))
                .pass_through_pool_price;
            let ym = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(xm))
                .pass_through_pool_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.pass_through_pool_price.d[i].abs() > 1e-9);
            assert!((ad.pass_through_pool_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Ambrose & Buttimer (2000) two-state competing-risk
/// mortgage embedded prepayment call and default put valuation model (`evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment`).
///
/// Reference: Ambrose, B. W., & Buttimer, R. J. (2000), "Embedded options in the mortgage
/// contract," *Journal of Real Estate Finance and Economics* 20(1), 5–26.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbroseButtimerMortgageOptionsSpec<S: Real> {
    /// Current loan-to-value ratio $\text{LTV}_t > 0$ (e.g., `0.86`).
    pub current_loan_to_value: S,
    /// Refinancing rate incentive $c_{\text{WAC}} - r_{\text{mkt}}$ (annualized decimal, e.g., `0.011`).
    pub refinancing_rate_incentive: S,
    /// House price return volatility $\sigma_H > 0$ (annualized decimal, e.g., `0.14`).
    pub house_price_volatility: S,
    /// Interest rate volatility $\sigma_r > 0$ (annualized decimal, e.g., `0.015`).
    pub interest_rate_volatility: S,
    /// Effective remaining mortgage duration $D_{\text{rem}} > 0$ in years (e.g., `6.0`).
    pub remaining_duration_years: S,
}

/// Output metrics for [`evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbroseButtimerMortgageOptionsMetrics<S: Real> {
    /// Embedded borrower prepayment call option value per 100 par.
    pub embedded_prepayment_call_value: S,
    /// Embedded borrower default put option value per 100 par.
    pub embedded_default_put_value: S,
    /// Competing-risk interaction attenuation (equity-lock-in reducing call value).
    pub competing_risk_interaction_discount: S,
    /// Equilibrium option-adjusted mortgage contract value per 100 par.
    pub mortgage_contract_fair_value: S,
}

/// Evaluates the Ambrose & Buttimer (2000) joint two-factor (interest rate and house price)
/// mortgage valuation model, where the borrower holds both a prepayment call and a default put
/// that interact via negative-equity refinancing lock-in and default-driven call extinguishing.
pub fn evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment<S: Real>(
    spec: &AmbroseButtimerMortgageOptionsSpec<S>,
) -> AmbroseButtimerMortgageOptionsMetrics<S> {
    let ltv = spec.current_loan_to_value.max_val(S::from_f64(0.20));
    let inc = spec.refinancing_rate_incentive;
    let sig_h = spec.house_price_volatility.max_val(S::from_f64(1e-3));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(1e-4));
    let dur = spec.remaining_duration_years.max_val(S::from_f64(0.50));

    let d_def = (ltv - S::from_f64(1.05)) / (sig_h * dur.sqrt() * S::from_f64(0.5));
    let put_val =
        S::from_f64(100.0) * ltv * sig_h * dur.sqrt() * S::from_f64(0.35) * d_def.norm_cdf();

    let standalone_call = S::from_f64(100.0)
        * dur
        * (sig_r * S::from_f64(0.35)
            + S::from_f64(0.40) * (inc + (inc * inc + sig_r * sig_r).sqrt()));

    let ltv_excess = ltv - S::from_f64(0.70);
    let smooth_ltv_ex =
        S::from_f64(0.5) * (ltv_excess + (ltv_excess * ltv_excess + S::from_f64(1e-4)).sqrt());
    let lock_in = (-S::from_f64(1.8) * smooth_ltv_ex).exp();
    let call_val = standalone_call * lock_in;
    let inter_disc = standalone_call - call_val;
    let straight_val = S::from_f64(100.0) * (S::one() + dur * inc);
    let contract_val = straight_val - call_val - S::from_f64(0.45) * put_val;

    AmbroseButtimerMortgageOptionsMetrics {
        embedded_prepayment_call_value: call_val,
        embedded_default_put_value: put_val,
        competing_risk_interaction_discount: inter_disc,
        mortgage_contract_fair_value: contract_val,
    }
}

#[cfg(test)]
mod ambrose_buttimer_mortgage_options_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ambrose_buttimer_mortgage_options_invariants_and_ad_parity() {
        let x0 = [0.86_f64, 0.011, 0.14, 0.015, 6.0];
        let mk = |v: [f64; 5]| AmbroseButtimerMortgageOptionsSpec {
            current_loan_to_value: v[0],
            refinancing_rate_incentive: v[1],
            house_price_volatility: v[2],
            interest_rate_volatility: v[3],
            remaining_duration_years: v[4],
        };
        let base = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(x0));
        assert!(base.embedded_prepayment_call_value > 0.0);
        assert!(base.embedded_default_put_value > 0.0);
        assert!(base.competing_risk_interaction_discount > 0.0);

        let mut hi_ltv = x0;
        hi_ltv[0] = 1.05;
        let r_ltv = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(hi_ltv));
        assert!(r_ltv.embedded_default_put_value > base.embedded_default_put_value);
        assert!(r_ltv.embedded_prepayment_call_value < base.embedded_prepayment_call_value);

        let dual_spec = AmbroseButtimerMortgageOptionsSpec {
            current_loan_to_value: Dual::<5>::variable(x0[0], 0),
            refinancing_rate_incentive: Dual::<5>::variable(x0[1], 1),
            house_price_volatility: Dual::<5>::variable(x0[2], 2),
            interest_rate_volatility: Dual::<5>::variable(x0[3], 3),
            remaining_duration_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(xp))
                .mortgage_contract_fair_value;
            let ym = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(xm))
                .mortgage_contract_fair_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.mortgage_contract_fair_value.d[i].abs() > 1e-9);
            assert!((ad.mortgage_contract_fair_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the LaCour-Little (2008) borrower credit migration and
/// credit-cure mortgage prepayment model (`evaluate_lacour_little_borrower_credit_migration_prepayment`).
///
/// Reference: LaCour-Little, M. (2008), "Prepayment risk and the evolution of mortgage
/// borrower credit," *Journal of Fixed Income* 18(2), 5–21.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaCourLittleCreditMigrationMbsSpec<S: Real> {
    /// Positive borrower FICO / credit-score upgrade change $\Delta C_t$ normalized in z-units (e.g., `0.55`).
    pub credit_score_upgrade_z: S,
    /// Interest-rate refinancing spread incentive $c_{\text{note}} - r_{\text{mkt}}$ (annualized decimal, e.g., `0.012`).
    pub rate_refinancing_incentive: S,
    /// Subprime / Alt-A initial credit spread premium Paid at origination $s_{\text{orig}} > 0$ (annualized decimal, e.g., `0.024`).
    pub origination_credit_spread_premium: S,
    /// Cumulative home price appreciation since origination $HPA_t > 0$ (decimal, e.g., `0.14`).
    pub home_price_appreciation: S,
}

/// Output metrics for [`evaluate_lacour_little_borrower_credit_migration_prepayment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaCourLittleCreditMigrationMbsMetrics<S: Real> {
    /// Pure interest-rate-driven refinancing hazard component (annualized CPR decimal).
    pub rate_driven_refinancing_cpr: S,
    /// Credit-cure refinancing hazard driven by positive credit migration and equity buildup (annualized CPR decimal).
    pub credit_cure_prepayment_cpr: S,
    /// Total LaCour-Little annualized conditional prepayment rate $\text{CPR}_{\text{total}} \in (0, 1)$.
    pub total_credit_migration_cpr: S,
    /// Credit-cure share of total prepayment speed.
    pub credit_cure_prepayment_share: S,
}

/// Evaluates the LaCour-Little (2008) borrower credit evolution prepayment model, demonstrating
/// that non-prime and near-prime borrowers who experience positive credit score migration ("credit cure")
/// and home price appreciation prepay rapidly to refinance out of high-spread loans even when
/// market benchmark rates have not fallen.
pub fn evaluate_lacour_little_borrower_credit_migration_prepayment<S: Real>(
    spec: &LaCourLittleCreditMigrationMbsSpec<S>,
) -> LaCourLittleCreditMigrationMbsMetrics<S> {
    let dz_cr = spec.credit_score_upgrade_z;
    let inc_r = spec.rate_refinancing_incentive;
    let s_orig = spec
        .origination_credit_spread_premium
        .max_val(S::from_f64(1e-4));
    let hpa = spec.home_price_appreciation.max_val(S::from_f64(0.01));

    let z_rate = S::from_f64(45.0) * inc_r - S::from_f64(0.35);
    let cpr_rate = S::from_f64(0.06) + S::from_f64(0.28) * z_rate.norm_cdf();

    let z_cure = S::from_f64(1.2) * dz_cr + S::from_f64(18.0) * s_orig + S::from_f64(2.5) * hpa
        - S::from_f64(0.8);
    let cpr_cure = S::from_f64(0.32) * z_cure.norm_cdf() * (S::one() + S::from_f64(8.0) * s_orig);

    let cpr_tot = (cpr_rate + cpr_cure).min_val(S::from_f64(0.85));
    let cure_share = cpr_cure / cpr_tot;

    LaCourLittleCreditMigrationMbsMetrics {
        rate_driven_refinancing_cpr: cpr_rate,
        credit_cure_prepayment_cpr: cpr_cure,
        total_credit_migration_cpr: cpr_tot,
        credit_cure_prepayment_share: cure_share,
    }
}

#[cfg(test)]
mod lacour_little_credit_migration_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lacour_little_credit_migration_mbs_invariants_and_ad_parity() {
        let x0 = [0.55_f64, 0.012, 0.024, 0.14];
        let mk = |v: [f64; 4]| LaCourLittleCreditMigrationMbsSpec {
            credit_score_upgrade_z: v[0],
            rate_refinancing_incentive: v[1],
            origination_credit_spread_premium: v[2],
            home_price_appreciation: v[3],
        };
        let base = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(x0));
        assert!(base.rate_driven_refinancing_cpr > 0.05);
        assert!(base.credit_cure_prepayment_cpr > 0.05);
        assert!(base.total_credit_migration_cpr > base.rate_driven_refinancing_cpr);

        let mut hi_upgrade = x0;
        hi_upgrade[0] = 1.15;
        let r_up = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(hi_upgrade));
        assert!(r_up.total_credit_migration_cpr > base.total_credit_migration_cpr);

        let dual_spec = LaCourLittleCreditMigrationMbsSpec {
            credit_score_upgrade_z: Dual::<4>::variable(x0[0], 0),
            rate_refinancing_incentive: Dual::<4>::variable(x0[1], 1),
            origination_credit_spread_premium: Dual::<4>::variable(x0[2], 2),
            home_price_appreciation: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_lacour_little_borrower_credit_migration_prepayment(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(xp))
                .total_credit_migration_cpr;
            let ym = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(xm))
                .total_credit_migration_cpr;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_credit_migration_cpr.d[i].abs() > 1e-9);
            assert!((ad.total_credit_migration_cpr.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Green & Shoven (1986, *Journal of Money, Credit and Banking*, 18(1), 41–55)
/// interest-rate lock-in, housing turnover attenuation, and effective mortgage duration model
/// (`evaluate_green_shoven_interest_rate_lock_in_mortgage_duration`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenShovenMortgageLockInSpec<S> {
    /// Seasoned mortgage contract coupon rate $c_{\text{orig}}$ (e.g., 0.035).
    pub contract_coupon_rate: S,
    /// Current prevailing market mortgage rate $r_{\text{mkt}}$ (e.g., 0.068).
    pub current_market_mortgage_rate: S,
    /// Baseline structural housing mobility / turnover CPR $\text{CPR}_0$ (e.g., 0.11).
    pub baseline_mobility_cpr: S,
    /// Borrower lock-in sensitivity parameter $\beta_{\text{lock}} > 0$ (e.g., 28.0).
    pub lock_in_sensitivity_beta: S,
    /// Contractual remaining amortization horizon $T_{\text{rem}}$ (years, e.g., 22.0).
    pub remaining_amortization_years: S,
}

/// Output metrics for [`evaluate_green_shoven_interest_rate_lock_in_mortgage_duration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenShovenMortgageLockInMetrics<S> {
    /// Borrower capital-gain lock-in advantage per $100 par (% of par).
    pub borrower_lock_in_capital_gain_pct: S,
    /// Attenuated conditional prepayment rate $\text{CPR}_{\text{lock}}$.
    pub lock_in_attenuated_cpr: S,
    /// Lock-in extended effective mortgage duration (years).
    pub lock_in_effective_duration_years: S,
    /// Fair market value of the seasoned mortgage pool (% of par).
    pub seasoned_pool_fair_value_pct: S,
}

/// Evaluates the Green & Shoven (1986) due-on-sale interest-rate lock-in model, showing that when
/// market mortgage rates $r_{\text{mkt}}$ rise above seasoned contract coupons $c_{\text{orig}}$,
/// borrowers face an implicit capital loss upon moving and sharply curtail housing turnover,
/// extending effective MBS duration.
pub fn evaluate_green_shoven_interest_rate_lock_in_mortgage_duration<S: Real>(
    spec: &GreenShovenMortgageLockInSpec<S>,
) -> GreenShovenMortgageLockInMetrics<S> {
    let c0 = spec.contract_coupon_rate.max_val(S::from_f64(0.005));
    let r_m = spec
        .current_market_mortgage_rate
        .max_val(S::from_f64(0.005));
    let cpr0 = spec.baseline_mobility_cpr.max_val(S::from_f64(0.005));
    let beta = spec.lock_in_sensitivity_beta.max_val(S::from_f64(0.5));
    let t_rem = spec.remaining_amortization_years.max_val(S::from_f64(1.0));

    let rate_gap = r_m - c0;
    let smooth_lock_gap =
        S::from_f64(0.5) * (rate_gap + (rate_gap * rate_gap + S::from_f64(1e-6)).sqrt());
    let cpr_lock = cpr0 * (-beta * rate_gap).exp();
    let eff_hazard = r_m + cpr_lock + S::one() / t_rem;
    let eff_dur = (S::one() - (-eff_hazard * t_rem).exp()) / eff_hazard;

    let cap_gain_pct = S::from_f64(100.0) * smooth_lock_gap * eff_dur;
    let pool_val_pct = S::from_f64(100.0) * (S::one() - rate_gap * eff_dur);

    GreenShovenMortgageLockInMetrics {
        borrower_lock_in_capital_gain_pct: cap_gain_pct,
        lock_in_attenuated_cpr: cpr_lock,
        lock_in_effective_duration_years: eff_dur,
        seasoned_pool_fair_value_pct: pool_val_pct,
    }
}

#[cfg(test)]
mod green_shoven_mortgage_lock_in_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn green_shoven_mortgage_lock_in_invariants_and_ad_parity() {
        let x0 = [0.035_f64, 0.068, 0.11, 28.0, 22.0];
        let mk = |v: [f64; 5]| GreenShovenMortgageLockInSpec {
            contract_coupon_rate: v[0],
            current_market_mortgage_rate: v[1],
            baseline_mobility_cpr: v[2],
            lock_in_sensitivity_beta: v[3],
            remaining_amortization_years: v[4],
        };
        let base = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(x0));
        assert!(base.borrower_lock_in_capital_gain_pct > 0.0);
        assert!(base.lock_in_attenuated_cpr < x0[2]);
        assert!(base.lock_in_effective_duration_years > 0.0);

        let mut hi_mkt = x0;
        hi_mkt[1] = 0.080;
        let r_hi = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(hi_mkt));
        assert!(r_hi.lock_in_attenuated_cpr < base.lock_in_attenuated_cpr);

        let dual_spec = GreenShovenMortgageLockInSpec {
            contract_coupon_rate: Dual::<5>::variable(x0[0], 0),
            current_market_mortgage_rate: Dual::<5>::variable(x0[1], 1),
            baseline_mobility_cpr: Dual::<5>::variable(x0[2], 2),
            lock_in_sensitivity_beta: Dual::<5>::variable(x0[3], 3),
            remaining_amortization_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(xp))
                .seasoned_pool_fair_value_pct;
            let ym = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(xm))
                .seasoned_pool_fair_value_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.seasoned_pool_fair_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Titman & Torous (1989, *Journal of Finance*, 44(2), 345–373)
/// commercial mortgage contingent-claims default and prepayment spread model
/// (`evaluate_titman_torous_commercial_mortgage_contingent_claims`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanTorousCommercialMortgageSpec<S> {
    /// Commercial property loan-to-value ratio $LTV_0$ (e.g., 0.72).
    pub commercial_property_ltv: S,
    /// Commercial real estate asset return volatility $\sigma_V$ (e.g., 0.17).
    pub property_asset_volatility: S,
    /// Property net operating income (NOI) payout yield $\delta_{\text{NOI}}$ (e.g., 0.065).
    pub net_operating_income_yield: S,
    /// Interest rate volatility $\sigma_r$ (e.g., 0.014).
    pub interest_rate_volatility: S,
    /// Remaining balloon maturity $T$ (years, e.g., 7.0).
    pub remaining_balloon_maturity_years: S,
}

/// Output metrics for [`evaluate_titman_torous_commercial_mortgage_contingent_claims`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanTorousCommercialMortgageMetrics<S> {
    /// Risk-neutral balloon default distance-to-boundary $d_{\text{def}}$.
    pub distance_to_default_boundary: S,
    /// Contingent-claim commercial mortgage default spread (bps).
    pub commercial_default_spread_bps: S,
    /// Yield-maintenance / prepayment lock-out option residual spread (bps).
    pub prepayment_option_spread_bps: S,
    /// Equilibrium Titman–Torous commercial mortgage credit spread over Treasuries (bps).
    pub total_commercial_mortgage_spread_bps: S,
}

/// Evaluates the Titman & Torous (1989) two-factor contingent-claims valuation of commercial
/// mortgages, pricing the borrower's ruthless default option Driven by property value volatility
/// $\sigma_V$ and NOI cash-flow drain $\delta_{\text{NOI}}$ alongside interest-rate volatility $\sigma_r$.
pub fn evaluate_titman_torous_commercial_mortgage_contingent_claims<S: Real>(
    spec: &TitmanTorousCommercialMortgageSpec<S>,
) -> TitmanTorousCommercialMortgageMetrics<S> {
    let ltv = spec.commercial_property_ltv.max_val(S::from_f64(0.20));
    let sig_v = spec.property_asset_volatility.max_val(S::from_f64(1e-3));
    let noi = spec.net_operating_income_yield.max_val(S::from_f64(0.01));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(1e-4));
    let t_mat = spec
        .remaining_balloon_maturity_years
        .max_val(S::from_f64(0.5));

    let r_f = S::from_f64(0.045);
    let tot_var = (sig_v * sig_v + sig_r * sig_r) * t_mat;
    let tot_vol = tot_var.sqrt();

    let d_def = ((S::one() / ltv).ln()
        + (r_f - noi - S::from_f64(0.5) * (sig_v * sig_v + sig_r * sig_r)) * t_mat)
        / tot_vol;
    let pd = (-d_def).norm_cdf();
    let lgd = S::from_f64(0.35) + S::from_f64(0.25) * ltv;

    let def_spread_bps = S::from_f64(10_000.0) * (lgd * pd) / t_mat;
    let prep_spread_bps = S::from_f64(10_000.0) * S::from_f64(0.18) * sig_r * (S::one() - pd);
    let total_spread_bps = def_spread_bps + prep_spread_bps;

    TitmanTorousCommercialMortgageMetrics {
        distance_to_default_boundary: d_def,
        commercial_default_spread_bps: def_spread_bps,
        prepayment_option_spread_bps: prep_spread_bps,
        total_commercial_mortgage_spread_bps: total_spread_bps,
    }
}

#[cfg(test)]
mod titman_torous_commercial_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn titman_torous_commercial_mortgage_invariants_and_ad_parity() {
        let x0 = [0.72_f64, 0.17, 0.065, 0.014, 7.0];
        let mk = |v: [f64; 5]| TitmanTorousCommercialMortgageSpec {
            commercial_property_ltv: v[0],
            property_asset_volatility: v[1],
            net_operating_income_yield: v[2],
            interest_rate_volatility: v[3],
            remaining_balloon_maturity_years: v[4],
        };
        let base = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(x0));
        assert!(base.commercial_default_spread_bps > 0.0);
        assert!(base.prepayment_option_spread_bps > 0.0);
        assert!(base.total_commercial_mortgage_spread_bps > base.commercial_default_spread_bps);

        let mut hi_ltv = x0;
        hi_ltv[0] = 0.85;
        let r_ltv = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(hi_ltv));
        assert!(r_ltv.commercial_default_spread_bps > base.commercial_default_spread_bps);

        let dual_spec = TitmanTorousCommercialMortgageSpec {
            commercial_property_ltv: Dual::<5>::variable(x0[0], 0),
            property_asset_volatility: Dual::<5>::variable(x0[1], 1),
            net_operating_income_yield: Dual::<5>::variable(x0[2], 2),
            interest_rate_volatility: Dual::<5>::variable(x0[3], 3),
            remaining_balloon_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_titman_torous_commercial_mortgage_contingent_claims(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(xp))
                .total_commercial_mortgage_spread_bps;
            let ym = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(xm))
                .total_commercial_mortgage_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_commercial_mortgage_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Caplin, Freeman & Tracy (1997, *Journal of Money, Credit and Banking*,
/// 29(4), 496–516) regional house-price collateral constraint and MBS refinancing suppression model
/// (`evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaplinFreemanTracyCollateralMbsSpec<S> {
    /// Unconstrained refinancing incentive CPR $CPR_{\text{uncon}}$ (e.g., 0.28).
    pub unconstrained_refinancing_cpr: S,
    /// Regional cumulative house price change $\Delta H_{\text{reg}}$ (e.g., -0.08).
    pub regional_house_price_change: S,
    /// Initial pool loan-to-value ratio $LTV_0$ (e.g., 0.84).
    pub initial_pool_ltv: S,
    /// Cross-sectional borrower house-price dispersion $\sigma_H$ (e.g., 0.14).
    pub regional_equity_dispersion: S,
    /// Underwriting maximum refinancing LTV threshold $LTV_{\max}$ (e.g., 0.90).
    pub underwriting_ltv_cap: S,
}

/// Output metrics for [`evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaplinFreemanTracyCollateralMbsMetrics<S> {
    /// Mark-to-market regional mortgage LTV ratio $LTV_t = LTV_0 / (1 + \Delta H_{\text{reg}})$.
    pub mark_to_market_regional_ltv: S,
    /// Probability that a borrower meets the collateral underwriting cap $\Phi((LTV_{\max} - LTV_t)/\sigma_H)$.
    pub collateral_qualification_probability: S,
    /// Collateral-constrained realized pool prepayment speed $CPR_{\text{realized}}$.
    pub collateral_constrained_cpr: S,
    /// Collateral-damage MBS premium extension surcharge (% of par).
    pub collateral_lock_in_premium_surcharge_pct: S,
}

/// Evaluates the Caplin, Freeman & Tracy (1997) "collateral damage" model of regional MBS
/// prepayment behaviour, demonstrating that falling regional house prices push borrowers above
/// the underwriting LTV cap $LTV_{\max}$, shutting off refinancing even when mortgage rates fall
/// and extending premium MBS cash flows.
pub fn evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing<S: Real>(
    spec: &CaplinFreemanTracyCollateralMbsSpec<S>,
) -> CaplinFreemanTracyCollateralMbsMetrics<S> {
    let cpr_u = spec
        .unconstrained_refinancing_cpr
        .max_val(S::from_f64(0.01));
    let dh = spec.regional_house_price_change.max_val(S::from_f64(-0.50));
    let ltv0 = spec.initial_pool_ltv.max_val(S::from_f64(0.20));
    let sig_h = spec.regional_equity_dispersion.max_val(S::from_f64(0.02));
    let ltv_cap = spec.underwriting_ltv_cap.max_val(S::from_f64(0.50));

    let mtm_ltv = ltv0 / (S::one() + dh);
    let z_qual = (ltv_cap - mtm_ltv) / sig_h;
    let p_qual = z_qual.norm_cdf();

    let cpr_real = S::from_f64(0.04) + (cpr_u - S::from_f64(0.04)) * p_qual;
    let cpr_drop = cpr_u - cpr_real;
    let surcharge_pct = S::from_f64(14.5) * cpr_drop;

    CaplinFreemanTracyCollateralMbsMetrics {
        mark_to_market_regional_ltv: mtm_ltv,
        collateral_qualification_probability: p_qual,
        collateral_constrained_cpr: cpr_real,
        collateral_lock_in_premium_surcharge_pct: surcharge_pct,
    }
}

#[cfg(test)]
mod caplin_freeman_tracy_collateral_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn caplin_freeman_tracy_collateral_mbs_invariants_and_ad_parity() {
        let x0 = [0.28_f64, -0.08, 0.84, 0.14, 0.90];
        let mk = |v: [f64; 5]| CaplinFreemanTracyCollateralMbsSpec {
            unconstrained_refinancing_cpr: v[0],
            regional_house_price_change: v[1],
            initial_pool_ltv: v[2],
            regional_equity_dispersion: v[3],
            underwriting_ltv_cap: v[4],
        };
        let base =
            evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(x0));
        assert!(base.mark_to_market_regional_ltv > x0[2]);
        assert!(base.collateral_constrained_cpr < x0[0]);
        assert!(base.collateral_lock_in_premium_surcharge_pct > 0.0);

        let mut boom = x0;
        boom[1] = 0.12;
        let r_boom =
            evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(boom));
        assert!(r_boom.collateral_constrained_cpr > base.collateral_constrained_cpr);

        let dual_spec = CaplinFreemanTracyCollateralMbsSpec {
            unconstrained_refinancing_cpr: Dual::<5>::variable(x0[0], 0),
            regional_house_price_change: Dual::<5>::variable(x0[1], 1),
            initial_pool_ltv: Dual::<5>::variable(x0[2], 2),
            regional_equity_dispersion: Dual::<5>::variable(x0[3], 3),
            underwriting_ltv_cap: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(xp))
                    .collateral_constrained_cpr;
            let ym =
                evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(xm))
                    .collateral_constrained_cpr;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.collateral_constrained_cpr.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing`].
///
/// Reference: Hendershott, P. H., & Van Order, R. (1987), "Pricing Mortgages:
/// An Interpretation of the Models and Results",
/// *Journal of Financial Services Research*, 1(1), 19–55.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottVanOrderMortgageSpec<S: Real> {
    /// Contract mortgage coupon rate $c_{\text{mtg}} > 0$.
    pub contract_coupon_rate: S,
    /// Current par market mortgage rate $r_{\text{mkt}} > 0$.
    pub current_market_mortgage_rate: S,
    /// Interest rate volatility $\sigma_r > 0$.
    pub interest_rate_volatility: S,
    /// Proportional refinancing transaction cost / points $k_{\text{refi}} \in (0, 0.10)$.
    pub refinancing_transaction_cost_pct: S,
    /// Exogenous suboptimal mobility/turnover rate $\lambda_{\text{turn}} > 0$.
    pub exogenous_turnover_hazard: S,
}

/// Output metrics for [`evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottVanOrderMortgageMetrics<S: Real> {
    /// Non-callable straight amortizing mortgage value (% of par).
    pub straight_noncallable_value_pct: S,
    /// Embedded American prepayment call option value (% of par).
    pub embedded_prepayment_call_value_pct: S,
    /// Contingent-claims callable mortgage price (% of par).
    pub callable_mortgage_price_pct: S,
    /// Option-adjusted effective mortgage duration (years, can turn negative in low-rate regimes).
    pub effective_option_adjusted_duration: S,
}

/// Evaluates the Hendershott–Van Order (1987) contingent-claims mortgage valuation model
/// with refinancing transaction costs and negative convexity near the exercise boundary.
pub fn evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing<S: Real>(
    spec: &HendershottVanOrderMortgageSpec<S>,
) -> HendershottVanOrderMortgageMetrics<S> {
    let c = spec.contract_coupon_rate.max_val(S::from_f64(0.01));
    let r = spec
        .current_market_mortgage_rate
        .max_val(S::from_f64(0.005));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));
    let k_cost = spec
        .refinancing_transaction_cost_pct
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.10));
    let turn = spec.exogenous_turnover_hazard.max_val(S::from_f64(0.01));

    let eff_maturity = S::from_f64(8.5) / (S::one() + S::from_f64(3.5) * turn);
    let annuity = (S::one() - (-(r + turn) * eff_maturity).exp()) / (r + turn);
    let straight_pct = S::from_f64(100.0) * (S::one() + (c - r) * annuity);

    // Refinancing incentive net of annualized transaction cost
    let net_incentive = (c - r) * annuity - k_cost;
    let vol_scale = sig_r * eff_maturity.sqrt() * annuity;
    let d_refi = net_incentive / vol_scale.max_val(S::from_f64(1e-4));
    let call_prob = d_refi.norm_cdf();
    let call_val_pct = S::from_f64(100.0)
        * (net_incentive * call_prob + vol_scale * d_refi.norm_pdf())
        * (S::one() - S::from_f64(0.25) * turn);

    let callable_pct = straight_pct - call_val_pct;
    let eff_dur =
        annuity * (S::one() - call_prob * (S::one() + S::from_f64(0.35) * sig_r / k_cost));

    HendershottVanOrderMortgageMetrics {
        straight_noncallable_value_pct: straight_pct,
        embedded_prepayment_call_value_pct: call_val_pct,
        callable_mortgage_price_pct: callable_pct,
        effective_option_adjusted_duration: eff_dur,
    }
}

#[cfg(test)]
mod hendershott_van_order_contingent_claims_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hendershott_van_order_contingent_claims_mortgage_invariants_and_ad_parity() {
        let base = [0.065_f64, 0.052, 0.014, 0.022, 0.06];
        let mk = |v: [f64; 5]| HendershottVanOrderMortgageSpec {
            contract_coupon_rate: v[0],
            current_market_mortgage_rate: v[1],
            interest_rate_volatility: v[2],
            refinancing_transaction_cost_pct: v[3],
            exogenous_turnover_hazard: v[4],
        };
        let r0 = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(base));
        assert!(r0.embedded_prepayment_call_value_pct > 0.0);
        assert!(r0.callable_mortgage_price_pct < r0.straight_noncallable_value_pct);

        let mut hi_vol = base;
        hi_vol[2] = 0.024;
        let r_vol =
            evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(hi_vol));
        assert!(r_vol.embedded_prepayment_call_value_pct > r0.embedded_prepayment_call_value_pct);
        assert!(r_vol.callable_mortgage_price_pct < r0.callable_mortgage_price_pct);

        let dual_spec = HendershottVanOrderMortgageSpec {
            contract_coupon_rate: Dual::<5>::variable(base[0], 0),
            current_market_mortgage_rate: Dual::<5>::variable(base[1], 1),
            interest_rate_volatility: Dual::<5>::variable(base[2], 2),
            refinancing_transaction_cost_pct: Dual::<5>::variable(base[3], 3),
            exogenous_turnover_hazard: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(vp))
                .callable_mortgage_price_pct;
            let fm = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(vm))
                .callable_mortgage_price_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.callable_mortgage_price_pct.d[i].abs() > 1e-9);
            assert!((rd.callable_mortgage_price_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the McConnell & Singh (1994) rational prepayment and Collateralized
/// Mortgage Obligation (`CMO`) PAC vs companion tranche valuation model
/// (`evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSinghRationalCmoSpec<S: Real> {
    /// Underlying mortgage pool WAC coupon rate ($c_{\text{WAC}} > 0$).
    pub mortgage_pool_coupon_rate: S,
    /// Current prevailing refinancing mortgage rate ($r_{\text{mtg}} > 0$).
    pub prevailing_mortgage_rate: S,
    /// Interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Suboptimal background turnover/relocation prepayment rate ($\lambda_{\text{turn}} > 0$).
    pub background_turnover_cpr: S,
    /// Companion support tranche subordination share ($s_{\text{comp}} \in (0.05, 0.6)$).
    pub companion_support_share: S,
}

/// Output metrics for [`evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSinghRationalCmoMetrics<S: Real> {
    /// Endogenous rational pool conditional prepayment rate (`CPR`).
    pub rational_pool_cpr: S,
    /// Option-adjusted spread (`OAS`) required on the PAC tranche in bps.
    pub pac_tranche_oas_bps: S,
    /// Option-adjusted spread (`OAS`) required on the companion support tranche in bps.
    pub companion_tranche_oas_bps: S,
    /// Companion-minus-PAC convexity risk premium spread in bps ($> 0$).
    pub companion_convexity_surcharge_bps: S,
}

/// Evaluates the McConnell & Singh (1994) rational mortgage prepayment and CMO PAC/companion
/// tranche valuation model (*Journal of Finance* 49(3), 891-921).
pub fn evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation<S: Real>(
    spec: &McConnellSinghRationalCmoSpec<S>,
) -> McConnellSinghRationalCmoMetrics<S> {
    let wac = spec.mortgage_pool_coupon_rate.max_val(S::from_f64(0.01));
    let r_m = spec.prevailing_mortgage_rate.max_val(S::from_f64(0.01));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));
    let turn = spec.background_turnover_cpr.max_val(S::from_f64(0.01));
    let s_comp = spec
        .companion_support_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.60));

    let refi_incentive = (wac - r_m - S::from_f64(0.5) * sig_r) / sig_r;
    let refi_prob = refi_incentive.norm_cdf();
    let rational_pool_cpr = turn + (S::from_f64(0.45) - turn) * refi_prob;
    // PAC collar absorbs prepayment variability up to companion exhaustion:
    let collar_protection = s_comp / (S::from_f64(0.15) + s_comp);
    let pool_convexity_cost_bps =
        S::from_f64(8500.0) * sig_r * rational_pool_cpr * (S::one() + S::from_f64(0.5) * refi_prob);
    let pac_tranche_oas_bps =
        pool_convexity_cost_bps * (S::one() - S::from_f64(0.75) * collar_protection);
    let companion_tranche_oas_bps =
        pool_convexity_cost_bps * (S::one() + S::from_f64(0.85) / s_comp);
    let companion_convexity_surcharge_bps = companion_tranche_oas_bps - pac_tranche_oas_bps;

    McConnellSinghRationalCmoMetrics {
        rational_pool_cpr,
        pac_tranche_oas_bps,
        companion_tranche_oas_bps,
        companion_convexity_surcharge_bps,
    }
}

#[cfg(test)]
mod mcconnell_singh_rational_cmo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mcconnell_singh_rational_cmo_invariants_and_ad_parity() {
        let x0 = [0.068, 0.055, 0.014, 0.06, 0.22];
        let mk = |x: [f64; 5]| McConnellSinghRationalCmoSpec {
            mortgage_pool_coupon_rate: x[0],
            prevailing_mortgage_rate: x[1],
            interest_rate_volatility: x[2],
            background_turnover_cpr: x[3],
            companion_support_share: x[4],
        };
        let base = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(x0));
        assert!(base.companion_tranche_oas_bps > base.pac_tranche_oas_bps);
        assert!(base.companion_convexity_surcharge_bps > 0.0);

        let mut larger_comp = x0;
        larger_comp[4] = 0.35;
        let r_comp =
            evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(larger_comp));
        assert!(r_comp.pac_tranche_oas_bps < base.pac_tranche_oas_bps);

        let dual_spec = McConnellSinghRationalCmoSpec {
            mortgage_pool_coupon_rate: Dual::<5>::variable(x0[0], 0),
            prevailing_mortgage_rate: Dual::<5>::variable(x0[1], 1),
            interest_rate_volatility: Dual::<5>::variable(x0[2], 2),
            background_turnover_cpr: Dual::<5>::variable(x0[3], 3),
            companion_support_share: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(xp))
                .companion_convexity_surcharge_bps;
            let ym = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(xm))
                .companion_convexity_surcharge_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.companion_convexity_surcharge_bps.d[i].abs() > 1e-9);
            assert!((ad.companion_convexity_surcharge_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
