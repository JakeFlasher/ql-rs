//! Path-dependent agency CMO valuation with smooth Stanton-style burnout.
use ql_ad::{Dual2, Real};
use ql_math::brent_solve;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum MbsPathOasError {
    InvalidInput(&'static str),
    SolverFailed,
}
impl fmt::Display for MbsPathOasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for MbsPathOasError {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmoClass {
    Pac,
    Support,
    InterestOnly,
    PrincipalOnly,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MbsPathOasSpec<T: Real = f64> {
    pub principal: T,
    pub coupon: T,
    pub periods: usize,
    pub dt: T,
    pub base_rate: T,
    pub volatility: T,
    pub burnout: T,
    pub tranche_targets: Vec<T>,
    pub classes: Vec<CmoClass>,
    pub oas: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MbsPathOasReport<T: Real = f64> {
    pub price: T,
    pub oas: T,
    pub cashflows: Vec<T>,
    pub tranche_principal: Vec<T>,
    pub key_rate_durations: Vec<T>,
    pub key_rate_convexities: Vec<T>,
    pub principal_conservation_error: T,
}

pub fn try_price_mbs_cmo_path_oas<T: Real>(
    s: &MbsPathOasSpec<T>,
) -> Result<MbsPathOasReport<T>, MbsPathOasError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            s.principal,
            s.coupon,
            s.dt,
            s.base_rate,
            s.volatility,
            s.burnout,
            s.oas,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || s.tranche_targets.iter().any(|x| !x.all_lanes_finite())
            || s.principal.val() < 0.0
            || s.periods == 0
            || s.dt.val() <= 0.0
            || s.coupon.val() < 0.0
        {
            return Err(MbsPathOasError::InvalidInput("invalid MBS terms"));
        }
        let mut rem = s.principal;
        let mut cfs = Vec::with_capacity(s.periods);
        let mut tr = vec![T::zero(); s.tranche_targets.len().max(1)];
        let mut pv = T::zero();
        for k in 0..s.periods {
            let t = s.dt * (k as f64 + 1.0);
            let rate = s.base_rate
                + s.volatility * T::from_f64(2.0 * (k as f64 + 0.5) / s.periods as f64 - 1.0);
            let burnout = (-(s.burnout.max_val(T::zero()) * rate.abs() * t)).exp();
            let smm = (T::from_f64(0.01)
                + T::from_f64(0.08) * (-(rate - s.base_rate)).exp() * burnout)
                .min_val(T::from_f64(0.95));
            let principal = (rem * smm).min_val(rem);
            let interest = rem * s.coupon * s.dt;
            let cf = interest + principal;
            rem -= principal;
            cfs.push(cf);
            pv += cf * (-(s.base_rate + s.oas) * t).exp();
            let mut left = principal;
            for (j, target) in s.tranche_targets.iter().enumerate() {
                let take = left.min_val((*target - tr[j]).max_val(T::zero()));
                tr[j] += take;
                left -= take;
            }
            if left.val() > 0.0 {
                tr[0] += left;
            }
            if rem.val() <= 1e-14 {
                break;
            }
        }
        let mut krd = Vec::new();
        let mut krc = Vec::new();
        for bump in [0.0001, 0.01, 0.05] {
            let b = T::from_f64(bump);
            let up = cfs
                .iter()
                .enumerate()
                .map(|(k, cf)| *cf * (-(s.base_rate + s.oas + b) * s.dt * ((k + 1) as f64)).exp())
                .fold(T::zero(), |a, x| a + x);
            let dn = cfs
                .iter()
                .enumerate()
                .map(|(k, cf)| *cf * (-(s.base_rate + s.oas - b) * s.dt * ((k + 1) as f64)).exp())
                .fold(T::zero(), |a, x| a + x);
            krd.push((dn - up) / (T::from_f64(2.0) * b * pv.max_val(T::from_f64(1e-14))));
            krc.push((up + dn - T::from_f64(2.0) * pv) / (b * b * pv.max_val(T::from_f64(1e-14))));
        }
        let principal_conservation_error = rem.abs();
        if !pv.all_lanes_finite()
            || !principal_conservation_error.all_lanes_finite()
            || cfs.iter().any(|x| !x.all_lanes_finite())
            || tr.iter().any(|x| !x.all_lanes_finite())
            || krd.iter().any(|x| !x.all_lanes_finite())
            || krc.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(MbsPathOasError::SolverFailed);
        }
        Ok(MbsPathOasReport {
            price: pv,
            oas: s.oas,
            cashflows: cfs,
            tranche_principal: tr,
            key_rate_durations: krd,
            key_rate_convexities: krc,
            principal_conservation_error,
        })
    })
}
pub fn solve_mbs_cmo_oas<T: Real>(
    s: &MbsPathOasSpec<T>,
    target_price: T,
) -> Result<MbsPathOasReport<T>, MbsPathOasError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !target_price.all_lanes_finite() || target_price.val() <= 0.0 {
            return Err(MbsPathOasError::InvalidInput(
                "target price must be finite and positive",
            ));
        }
        if [
            s.principal,
            s.coupon,
            s.dt,
            s.base_rate,
            s.volatility,
            s.burnout,
            s.oas,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || s.tranche_targets.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(MbsPathOasError::InvalidInput("invalid MBS terms"));
        }

        let mut scalar_spec = MbsPathOasSpec {
            principal: s.principal.val(),
            coupon: s.coupon.val(),
            periods: s.periods,
            dt: s.dt.val(),
            base_rate: s.base_rate.val(),
            volatility: s.volatility.val(),
            burnout: s.burnout.val(),
            tranche_targets: s.tranche_targets.iter().map(|x| x.val()).collect(),
            classes: s.classes.clone(),
            oas: s.oas.val(),
        };
        let initial_report = try_price_mbs_cmo_path_oas(&scalar_spec)?;
        let cfs = &initial_report.cashflows;
        let base_rate = scalar_spec.base_rate;
        let dt = scalar_spec.dt;
        let target = target_price.val();
        if !cfs.iter().any(|&cf| cf > 0.0) {
            return Err(MbsPathOasError::SolverFailed);
        }

        let eval_scalar = |oas: f64| -> (f64, f64) {
            let mut pv = 0.0;
            let mut df = 0.0;
            for (k, &cf) in cfs.iter().enumerate() {
                let t = dt * (k as f64 + 1.0);
                let w = cf * (-(base_rate + oas) * t).exp();
                pv += w;
                df -= w * t;
            }
            (pv - target, df)
        };

        let mut x = scalar_spec.oas;
        let mut converged = None;
        for _ in 0..64 {
            let (f, d) = eval_scalar(x);
            if !f.is_finite() || !d.is_finite() {
                break;
            }
            if f.abs() < 1e-12 * target.max(1.0) && f.abs() < 1e-10 {
                converged = Some(x);
                break;
            }
            if d.abs() < 1e-15 {
                break;
            }
            let step = (f / d).clamp(-2.0, 2.0);
            let xn = x - step;
            if !xn.is_finite() {
                break;
            }
            if (xn - x).abs() <= 1e-13 * (1.0 + xn.abs()) {
                let (fc, _) = eval_scalar(xn);
                if fc.is_finite() && fc.abs() < 1e-10 {
                    converged = Some(xn);
                }
                break;
            }
            x = xn;
        }

        let x_star = match converged {
            Some(r) => r,
            None => {
                let f = |oas: f64| eval_scalar(oas).0;
                let anchor = if eval_scalar(scalar_spec.oas).0.is_finite() {
                    scalar_spec.oas
                } else {
                    0.0
                };
                let f_anchor = f(anchor);
                if !f_anchor.is_finite() {
                    return Err(MbsPathOasError::SolverFailed);
                }
                let mut lo = anchor;
                let mut f_lo = f_anchor;
                let mut step = 0.5_f64;
                while f_lo < 0.0 && lo > -100.0 {
                    let next_lo = (lo - step).max(-100.0);
                    let fm = f(next_lo);
                    if !fm.is_finite() {
                        let (mut bad, mut good) = (next_lo, lo);
                        for _ in 0..64 {
                            let mid = 0.5 * (bad + good);
                            let f_mid = f(mid);
                            if !f_mid.is_finite() {
                                bad = mid;
                            } else if f_mid >= 0.0 {
                                lo = mid;
                                f_lo = f_mid;
                                break;
                            } else {
                                good = mid;
                                lo = mid;
                                f_lo = f_mid;
                            }
                        }
                        break;
                    }
                    lo = next_lo;
                    f_lo = fm;
                    step *= 2.0;
                }
                let mut hi = anchor;
                let mut f_hi = f_anchor;
                step = 0.5;
                while f_hi > 0.0 && hi < 100.0 {
                    let next_hi = (hi + step).min(100.0);
                    let fm = f(next_hi);
                    if !fm.is_finite() {
                        break;
                    }
                    hi = next_hi;
                    f_hi = fm;
                    step *= 2.0;
                }
                if !f_lo.is_finite() || !f_hi.is_finite() || f_lo * f_hi > 0.0 {
                    return Err(MbsPathOasError::SolverFailed);
                }
                brent_solve(f, lo, hi, 1e-13, 200).map_err(|_| MbsPathOasError::SolverFailed)?
            }
        };

        scalar_spec.oas = x_star;
        let check = try_price_mbs_cmo_path_oas(&scalar_spec)?;
        if !x_star.is_finite() || (check.price - target).abs() >= 1e-10 {
            return Err(MbsPathOasError::SolverFailed);
        }

        // Evaluate exact 2nd-order derivative wrt OAS via Dual2<1> at x_star, and
        // preserve full parameter mixed partials via f_x in T for try_ift_lift_1d.
        let d2_spec = MbsPathOasSpec {
            principal: Dual2::<1>::from_value(scalar_spec.principal),
            coupon: Dual2::from_value(scalar_spec.coupon),
            periods: scalar_spec.periods,
            dt: Dual2::from_value(scalar_spec.dt),
            base_rate: Dual2::from_value(scalar_spec.base_rate),
            volatility: Dual2::from_value(scalar_spec.volatility),
            burnout: Dual2::from_value(scalar_spec.burnout),
            tranche_targets: scalar_spec
                .tranche_targets
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
            classes: scalar_spec.classes.clone(),
            oas: Dual2::variable(x_star, 0),
        };
        let jet = try_price_mbs_cmo_path_oas(&d2_spec)?.price;

        let mut t = s.clone();
        t.oas = T::from_f64(x_star);
        let r_star = try_price_mbs_cmo_path_oas(&t)?;
        let mut f_x_t = T::zero();
        for (k, &cf) in r_star.cashflows.iter().enumerate() {
            let tk = s.dt * (k as f64 + 1.0);
            f_x_t -= cf * tk * (-(s.base_rate + T::from_f64(x_star)) * tk).exp();
        }
        let oas_t =
            ql_ad::try_ift_lift_1d(x_star, |_| r_star.price - target_price, f_x_t, jet.d2[0][0])
                .map_err(|_| MbsPathOasError::SolverFailed)?;

        t.oas = oas_t;
        try_price_mbs_cmo_path_oas(&t)
    })
}
