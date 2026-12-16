//! CSDC pledge eligibility and C-ROSS II hedge-recognition kernels.
use ql_ad::Real;
use std::fmt;
#[derive(Clone, Debug, PartialEq)]
pub enum CsdcRepoError {
    InvalidInput(&'static str),
    SolverFailed,
}
impl fmt::Display for CsdcRepoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for CsdcRepoError {}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CreditRating {
    AAA,
    AA,
    A,
    BBB,
    BB,
    Unrated,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outlook {
    Negative,
    Stable,
    Positive,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsdcPledgeEligibility {
    pub issue_rating: CreditRating,
    pub issuer_rating: CreditRating,
    pub issuer_outlook: Outlook,
    pub issue_date_day: i32,
    pub private_eb: bool,
}
pub fn csdc_pledge_eligible(s: CsdcPledgeEligibility) -> bool {
    if s.private_eb {
        return false;
    }
    let cutoff = if s.issue_date_day > 1_000_000 {
        20_170_407
    } else {
        17_0407
    };
    let old = s.issue_date_day < cutoff;
    let issue = if old {
        s.issue_rating >= CreditRating::AA
    } else {
        s.issue_rating == CreditRating::AAA
    };
    let issuer = s.issuer_rating >= CreditRating::AA && s.issuer_outlook != Outlook::Negative;
    issue && issuer
}
pub fn standard_bond_conversion_ratio<T: Real>(
    eligible: bool,
    market_value: T,
    delta0: T,
    concentration: T,
    haircut: T,
) -> T {
    if !eligible {
        return T::zero();
    }
    (market_value.max_val(T::zero()) * delta0 * concentration * haircut)
        .min_val(T::one())
        .max_val(T::zero())
}
#[derive(Clone, Debug, PartialEq)]
pub struct CrossRossHedge<T: Real = f64> {
    pub cb_equity_exposure: T,
    pub eb_equity_exposure: T,
    pub ic_exposure: T,
    pub im_exposure: T,
    pub etf_option_exposure: T,
    pub hedge_notional: T,
    pub hedge_maturity_months: u32,
    pub effectiveness: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CrossRossReport<T: Real = f64> {
    pub ir_capital: T,
    pub equity_capital: T,
    pub recognized_hedge: T,
    pub excess_naked_short: T,
    pub total_market_capital: T,
}
pub fn evaluate_cross_ross_phase2<T: Real>(
    s: &CrossRossHedge<T>,
) -> Result<CrossRossReport<T>, CsdcRepoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if s.hedge_maturity_months < 1
            || ![
                s.cb_equity_exposure,
                s.eb_equity_exposure,
                s.ic_exposure,
                s.im_exposure,
                s.etf_option_exposure,
                s.hedge_notional,
                s.effectiveness,
            ]
            .iter()
            .all(|x| x.all_lanes_finite())
            || s.effectiveness.val() < 0.0
        {
            return Err(CsdcRepoError::InvalidInput("hedge maturity/effectiveness"));
        }
        let eq = s.cb_equity_exposure + s.eb_equity_exposure;
        let corridor = s.effectiveness.val() >= 0.8 && s.effectiveness.val() <= 1.25;
        let rec = if corridor {
            s.hedge_notional
                .min_val((s.ic_exposure + s.im_exposure + s.etf_option_exposure).max_val(T::zero()))
        } else {
            T::zero()
        };
        let excess = (eq - rec).max_val(T::zero());
        let report = CrossRossReport {
            ir_capital: T::zero(),
            equity_capital: eq * T::from_f64(0.23),
            recognized_hedge: rec,
            excess_naked_short: excess,
            total_market_capital: eq * T::from_f64(0.23) + excess * T::from_f64(0.35),
        };
        if ![
            report.ir_capital,
            report.equity_capital,
            report.recognized_hedge,
            report.excess_naked_short,
            report.total_market_capital,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(CsdcRepoError::SolverFailed);
        }
        Ok(report)
    })
}
#[derive(Clone, Debug, PartialEq)]
pub struct CsdcRepoPideSpec<T: Real = f64> {
    pub grid: Vec<T>,
    pub dt: T,
    pub rate: T,
    pub loss_rate: T,
    pub loan_to_value: T,
    pub eligibility: CsdcPledgeEligibility,
    pub initial: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CsdcRepoPideReport<T: Real = f64> {
    pub values: Vec<T>,
    pub conversion_ratio: T,
    pub residual: T,
    pub iterations: usize,
}
pub fn solve_csdc_repo_solvency<T: Real>(
    s: &CsdcRepoPideSpec<T>,
) -> Result<CsdcRepoPideReport<T>, CsdcRepoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if s.grid.len() < 2
            || s.initial.len() != s.grid.len()
            || !s.dt.all_lanes_finite()
            || s.dt.val() <= 0.0
            || !s.rate.all_lanes_finite()
            || s.rate.val() < 0.0
            || !s.loss_rate.all_lanes_finite()
            || !s.loan_to_value.all_lanes_finite()
            || s.grid.iter().any(|x| !x.all_lanes_finite())
            || s.initial.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(CsdcRepoError::InvalidInput("grid/time step"));
        }
        let mut v = s.initial.clone();
        let rho = standard_bond_conversion_ratio(
            csdc_pledge_eligible(s.eligibility),
            T::one(),
            T::one(),
            s.loan_to_value,
            T::one(),
        );
        if !rho.all_lanes_finite() {
            return Err(CsdcRepoError::SolverFailed);
        }
        for it in 0..128 {
            let old = v.clone();
            for i in 1..v.len() - 1 {
                let lap = (old[i - 1] - T::from_f64(2.0) * old[i] + old[i + 1])
                    / (s.grid[i] - s.grid[i - 1])
                        .abs()
                        .max_val(T::from_f64(1e-12))
                        .powf(2.0);
                v[i] = (old[i] + s.dt * lap * s.loss_rate) / (T::one() + s.dt * s.rate);
            }
            if v.iter().any(|x| !x.all_lanes_finite()) {
                return Err(CsdcRepoError::SolverFailed);
            }
            let err = v
                .iter()
                .zip(old.iter())
                .map(|(a, b)| (a.val() - b.val()).abs())
                .fold(0.0_f64, |acc, d| {
                    if acc.is_nan() || d.is_nan() {
                        f64::NAN
                    } else if d > acc {
                        d
                    } else {
                        acc
                    }
                });
            if !err.is_finite() {
                return Err(CsdcRepoError::SolverFailed);
            }
            if err < 1e-10 {
                return Ok(CsdcRepoPideReport {
                    values: v,
                    conversion_ratio: rho,
                    residual: T::from_f64(err),
                    iterations: it + 1,
                });
            }
        }
        Err(CsdcRepoError::SolverFailed)
    })
}
