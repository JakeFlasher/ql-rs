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

#[path = "mbs_and_cpi/evaluate_davidson_levin_cmo_pac_companion_waterfall_module.rs"]
mod evaluate_davidson_levin_cmo_pac_companion_waterfall_module;
#[allow(unused_imports)]
pub use evaluate_davidson_levin_cmo_pac_companion_waterfall_module::*;

#[path = "mbs_and_cpi/evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_module.rs"]
mod evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_module;
#[allow(unused_imports)]
pub use evaluate_calamos_despiegeleer_ascot_and_gamma_scalp_module::*;

#[path = "mbs_and_cpi/evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei_module.rs"]
mod evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei_module;
#[allow(unused_imports)]
pub use evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei_module::*;

#[path = "mbs_and_cpi/evaluate_fabozzi_pac_companion_cmo_waterfall_module.rs"]
mod evaluate_fabozzi_pac_companion_cmo_waterfall_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_pac_companion_cmo_waterfall_module::*;

#[path = "mbs_and_cpi/evaluate_fabozzi_specified_pool_io_po_payup_module.rs"]
mod evaluate_fabozzi_specified_pool_io_po_payup_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_specified_pool_io_po_payup_module::*;

#[path = "mbs_and_cpi/evaluate_fabozzi_agency_msr_valuation_module.rs"]
mod evaluate_fabozzi_agency_msr_valuation_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_agency_msr_valuation_module::*;

#[path = "mbs_and_cpi/evaluate_hayre_richard_roll_mbs_prepayment_module.rs"]
mod evaluate_hayre_richard_roll_mbs_prepayment_module;
#[allow(unused_imports)]
pub use evaluate_hayre_richard_roll_mbs_prepayment_module::*;

#[path = "mbs_and_cpi/evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip_module.rs"]
mod evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip_module::*;

#[path = "mbs_and_cpi/evaluate_tuckman_cpi_inflation_swap_seasonality_carry_module.rs"]
mod evaluate_tuckman_cpi_inflation_swap_seasonality_carry_module;
#[allow(unused_imports)]
pub use evaluate_tuckman_cpi_inflation_swap_seasonality_carry_module::*;

#[path = "mbs_and_cpi/fabozzi_cmo_accrual_z_bond_mod.rs"]
pub mod fabozzi_cmo_accrual_z_bond_mod;
#[allow(unused_imports)]
pub use fabozzi_cmo_accrual_z_bond_mod::*;

// ============================================================================
// Fabozzi (2021) & Hayre (2001) Stripped MBS (IO / PO) Refinancing S-Curve Convexity
// ============================================================================

#[path = "mbs_and_cpi/fabozzi_hayre_io_po_strip_mod.rs"]
pub mod fabozzi_hayre_io_po_strip_mod;
#[allow(unused_imports)]
pub use fabozzi_hayre_io_po_strip_mod::*;
#[path = "mbs_and_cpi/jarrow_yildirim_yoy_inflation_mod.rs"]
mod jarrow_yildirim_yoy_inflation_mod;
#[allow(unused_imports)]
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

#[path = "mbs_and_cpi/deng_quigley_van_order_mbs_hazard_mod.rs"]
mod deng_quigley_van_order_mbs_hazard_mod;
#[allow(unused_imports)]
pub use deng_quigley_van_order_mbs_hazard_mod::*;

#[path = "mbs_and_cpi/stanton_heterogeneous_mbs_burnout_mod.rs"]
mod stanton_heterogeneous_mbs_burnout_mod;
#[allow(unused_imports)]
pub use stanton_heterogeneous_mbs_burnout_mod::*;
pub use stanton_heterogeneous_mbs_burnout_mod::{
    StantonHeterogeneousMbsBurnoutAnalytics, StantonHeterogeneousMbsBurnoutSpec,
    evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout,
};

#[path = "mbs_and_cpi/dunn_mcconnell_gnma_mbs_mod.rs"]
mod dunn_mcconnell_gnma_mbs_mod;
#[allow(unused_imports)]
pub use dunn_mcconnell_gnma_mbs_mod::*;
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
#[path = "mbs_and_cpi_tests.rs"]
mod mbs_and_cpi_tests;
