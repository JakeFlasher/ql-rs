//! Path-dependent agency CMO valuation with smooth Stanton-style burnout.
use ql_ad::Real;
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
    if !s.principal.val().is_finite()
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
        let smm = (T::from_f64(0.01) + T::from_f64(0.08) * (-(rate - s.base_rate)).exp() * burnout)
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
    Ok(MbsPathOasReport {
        price: pv,
        oas: s.oas,
        cashflows: cfs,
        tranche_principal: tr,
        key_rate_durations: krd,
        key_rate_convexities: krc,
        principal_conservation_error: rem.abs(),
    })
}
pub fn solve_mbs_cmo_oas<T: Real>(
    s: &MbsPathOasSpec<T>,
    target_price: T,
) -> Result<MbsPathOasReport<T>, MbsPathOasError> {
    let mut x = s.oas.val();
    for _ in 0..32 {
        let mut t = s.clone();
        t.oas = T::from_f64(x);
        let r = try_price_mbs_cmo_path_oas(&t)?;
        let f = r.price.val() - target_price.val();
        if f.abs() < 1e-10 {
            return Ok(r);
        }
        let h = 1e-5;
        t.oas = T::from_f64(x + h);
        let d = (try_price_mbs_cmo_path_oas(&t)?.price.val() - r.price.val()) / h;
        if d.abs() < 1e-14 {
            break;
        }
        x -= f / d;
    }
    let mut t = s.clone();
    t.oas = T::from_f64(x);
    try_price_mbs_cmo_path_oas(&t)
}
