//! CSDC pledge eligibility and C-ROSS II hedge-recognition kernels.
use ql_ad::{Real, ScaledJetCoeff};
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
    /// Listing or prospectus publication date for the 2017 transition,
    /// YYYYMMDD or the legacy YYMMDD for dates in this century.
    pub issue_date_day: i32,
    pub private_eb: bool,
}
/// ChinaClear 2017 No. 47, article 3(2). The issuer rating is the
/// caller-resolved minimum. Other admission checks are outside this screen.
pub fn csdc_pledge_eligible(s: CsdcPledgeEligibility) -> bool {
    let cutoff = if s.issue_date_day > 999_999 {
        20170407
    } else {
        170407
    };
    let issue_ok = s.issue_rating == CreditRating::AAA
        || (s.issue_date_day <= cutoff && s.issue_rating == CreditRating::AA);
    let issuer_ok = s.issuer_rating == CreditRating::AAA
        || (s.issuer_rating == CreditRating::AA && s.issuer_outlook != Outlook::Negative);
    !s.private_eb && s.issue_date_day > 0 && issue_ok && issuer_ok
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
    let mv = market_value.max_val(T::zero());
    let factors = [mv, delta0, concentration, haircut];
    let product = if factors
        .iter()
        .all(|v| v.val() == 0. || (1e-60..=1e60).contains(&v.val().abs()))
    {
        mv * delta0 * concentration * haircut
    } else {
        T::sum_products(&[(ScaledJetCoeff::from_f64(1.), factors)])
    };
    product.min_val(T::one()).max_val(T::zero())
}
#[derive(Clone, Debug, PartialEq)]
pub struct CrossRossHedge<T: Real = f64> {
    /// Recognized market value of convertible bonds.
    pub cb_equity_exposure: T,
    /// Recognized market value of exchangeable bonds.
    pub eb_equity_exposure: T,
    /// Net IC, IM and ETF option capacities in equivalent short units
    /// for the economic coverage diagnostic.
    pub ic_exposure: T,
    pub im_exposure: T,
    pub etf_option_exposure: T,
    /// Gross short notional in stock-index futures equivalents.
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
/// Simplified gross capital under C-ROSS II rule 8, articles 34–35.
/// A convertible-only book has no listed ordinary stock capital against
/// which to offset the index short. The 80–125% effectiveness band only
/// screens economic coverage. It does not establish accounting eligibility.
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
            || s.cb_equity_exposure.val() < 0.
            || s.eb_equity_exposure.val() < 0.
            || s.hedge_notional.val() < 0.
            || s.effectiveness.val() < 0.0
        {
            return Err(CsdcRepoError::InvalidInput("hedge maturity/effectiveness"));
        }
        let equity_capital = s.cb_equity_exposure * 0.23 + s.eb_equity_exposure * 0.23;
        let recognized_hedge = if (0.8..=1.25).contains(&s.effectiveness.val()) {
            let capacity = s.ic_exposure + s.im_exposure + s.etf_option_exposure;
            s.hedge_notional
                .min_val(capacity.max_val(T::zero()))
                .min_val(s.cb_equity_exposure + s.eb_equity_exposure)
        } else {
            T::zero()
        };
        let report = CrossRossReport {
            ir_capital: T::zero(),
            equity_capital,
            recognized_hedge,
            excess_naked_short: s.hedge_notional - recognized_hedge,
            total_market_capital: equity_capital + s.hedge_notional * 0.35,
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
    /// Positive relaxation step retained for compatibility. It cancels at equilibrium.
    pub dt: T,
    pub rate: T,
    pub loss_rate: T,
    pub loan_to_value: T,
    pub eligibility: CsdcPledgeEligibility,
    /// Endpoints are fixed. The interior survives only if both operator rates vanish.
    pub initial: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CsdcRepoPideReport<T: Real = f64> {
    pub values: Vec<T>,
    pub conversion_ratio: T,
    /// Largest absolute row defect after normalizing the diagonal to one.
    pub residual: T,
    pub iterations: usize,
}
// Positive row coefficients for L(V_i - V_prev) + R(V_i - V_next) + Q V_i = 0.
// Multiplication by h_left * h_right / 2 avoids dividing by a squared mesh width.
fn repo_row<T: Real>(left: T, right: T, rate: T, loss: T) -> (T, T, T) {
    let span = left + right;
    if [left, right, rate, loss]
        .iter()
        .all(|v| v.val() == 0. || (1e-60..=1e60).contains(&v.val().abs()))
    {
        let f = loss / span;
        return (f * right, f * left, rate * left * right * 0.5);
    }
    let w = ScaledJetCoeff::from_f64;
    let scale = w(1.) / (w(loss.val()) + w(rate.val()) * w(left.val()) * w(right.val()) * 0.5);
    let diffusion = T::sum_products(&[(scale, [loss])]);
    let discount = T::sum_products(&[(scale * 0.5, [rate, left, right])]);
    let share = |x: T| {
        if span.val().is_finite() {
            x / span
        } else {
            x * 0.5 / (left * 0.5 + right * 0.5)
        }
    };
    (diffusion * share(right), diffusion * share(left), discount)
}

/// Solve the fixed-boundary stationary equation
/// `loss_rate * V'' = rate * V` on an increasing grid. The pledge conversion
/// ratio is reported separately. This model has no jump kernel.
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
            || s.loan_to_value.val() < 0.
            || s.grid.iter().any(|x| !x.all_lanes_finite())
            || s.grid
                .windows(2)
                .any(|p| p[0].val() >= p[1].val() || !(p[1].val() - p[0].val()).is_finite())
            || s.initial.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(CsdcRepoError::InvalidInput("grid/time step"));
        }
        if s.loss_rate.val() < 0. {
            return Err(CsdcRepoError::SolverFailed);
        }
        let conversion_ratio = if csdc_pledge_eligible(s.eligibility) {
            s.loan_to_value.min_val(T::one()).max_val(T::zero())
        } else {
            T::zero()
        };
        let n = s.grid.len();
        if n == 2 || (s.loss_rate.val() == 0. && s.rate.val() == 0.) {
            return Ok(CsdcRepoPideReport {
                values: s.initial.clone(),
                conversion_ratio,
                residual: T::zero(),
                iterations: 0,
            });
        }
        let step = s.grid[1].val() - s.grid[0].val();
        let uniform = s.grid.iter().all(|x| !x.has_nonzero_derivative_lanes())
            && s.grid.windows(2).all(|p| p[1].val() - p[0].val() == step);
        let constant = uniform.then(|| {
            let h = T::from_f64(step);
            repo_row(h, h, s.rate, s.loss_rate)
        });

        // Thomas elimination with the row sum carried separately. On a
        // clustered grid the pivot can disappear in 1 - multiplier * link.
        let mut rows = Vec::with_capacity(n - 2);
        let mut values = s.initial.clone();
        let mut complement = T::one();
        for (i, w) in s.grid.windows(3).enumerate() {
            let (left, right, discount) =
                constant.unwrap_or_else(|| repo_row(w[1] - w[0], w[2] - w[1], s.rate, s.loss_rate));
            let rest = left * complement + discount;
            let pivot = right + rest;
            complement = rest / pivot;
            values[i + 1] = values[i] * (left / pivot);
            let diag = left.val() + right.val() + discount.val();
            rows.push((right / pivot, left.val() / diag, right.val() / diag));
        }
        for (i, &(link, _, _)) in rows.iter().enumerate().rev() {
            let next = values[i + 2];
            values[i + 1] += link * next;
        }
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err(CsdcRepoError::SolverFailed);
        }
        let mut residual = 0_f64;
        for ((_, left, right), w) in rows.into_iter().zip(values.windows(3)) {
            let defect = (-left).mul_add(w[0].val(), (-right).mul_add(w[2].val(), w[1].val()));
            if !defect.is_finite() {
                return Err(CsdcRepoError::SolverFailed);
            }
            residual = residual.max(defect.abs());
        }
        Ok(CsdcRepoPideReport {
            values,
            conversion_ratio,
            residual: T::from_f64(residual),
            iterations: 1,
        })
    })
}
