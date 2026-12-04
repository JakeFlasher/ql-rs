use super::{MarketModelError, MarketModelPath, finite};
use ql_ad::Real;

type Result<T> = std::result::Result<T, MarketModelError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarketExerciseKind {
    EnterPhysical,
    EnterCash,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarketExerciseTerms<T: Real = f64> {
    pub kind: MarketExerciseKind,
    /// The underlying receives floating minus fixed when true.
    pub pay_fixed: bool,
    pub notional: T,
    pub strike: T,
    pub first_reset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarketExerciseRight<T: Real = f64> {
    /// Notice at tenor reset T_notice, before its coupon entitlement is determined.
    pub notice: usize,
    /// First swap period entered or removed, possibly later than notice.
    pub effective: usize,
    /// Absolute domestic cash owed on election; negative is a rebate. Paid at notice by default.
    pub fee: T,
}

/// Coupon on one tenor interval. Notional is outstanding face, not a
/// principal cashflow. A zero face can represent a fully amortized period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExerciseSwapCoupon<T: Real = f64> {
    pub notional: T,
    pub fixed_rate: T,
    pub fixed_accrual: f64,
    pub floating_accrual: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TenorPayment {
    #[default]
    AtNotice,
    /// A tenor bond maturity; use index i+1 for a standard forward coupon i.
    Bond(usize),
    /// Date on the model clock; interpolate the two live tenor discount factors.
    LogDiscount(f64),
    /// Date on the model clock; use the simple-interest short-bond convention.
    SimpleInterest(f64),
}
pub use TenorPayment as ExercisePayment;
impl TenorPayment {
    pub(super) fn validate(self, tenor: &[f64], start: usize) -> Result<()> {
        let t = *tenor.get(start).ok_or(MarketModelError::Index)?;
        match self {
            Self::Bond(i) if i < start || i >= tenor.len() => Err(MarketModelError::Index),
            _ if self
                .time()
                .is_some_and(|x| !x.is_finite() || x < t || x > tenor[tenor.len() - 1]) =>
            {
                Err(MarketModelError::Index)
            }
            _ => Ok(()),
        }
    }
    fn time(self) -> Option<f64> {
        match self {
            Self::AtNotice | Self::Bond(_) => None,
            Self::LogDiscount(t) | Self::SimpleInterest(t) => Some(t),
        }
    }
    pub(super) fn pv<T: Real>(
        self,
        path: &MarketModelPath<'_, T>,
        notice: usize,
        amount: T,
    ) -> Result<T> {
        match self {
            Self::AtNotice => path.cashflow_pv(notice, amount),
            Self::Bond(i) => path.cashflow_pv(i, amount),
            Self::LogDiscount(t) => path.cashflow_pv_at(t, amount),
            Self::SimpleInterest(t) => path.simple_interest_cashflow_pv_at(t, amount),
        }
    }
}

/// The cash-equivalent amount is measured at notice, then paid unchanged.
/// The fee can be payable separately. Physical swap coupons are never delayed
/// by these settings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MarketExerciseSettlement {
    pub cash: ExercisePayment,
    pub fee: ExercisePayment,
}

/// A single-curve swap with exercise on specified tenor resets. Each coupon
/// fixes at T_i and pays at T_(i+1). Fixed and floating leg accruals are explicit.
#[derive(Clone, Debug)]
pub struct MarketExerciseSwap<T: Real = f64> {
    kind: MarketExerciseKind,
    pay_fixed: bool,
    first: usize,
    coupons: Vec<ExerciseSwapCoupon<T>>,
    settlements: Vec<MarketExerciseSettlement>,
    rights: Vec<MarketExerciseRight<T>>,
}

impl<T: Real> MarketExerciseSwap<T> {
    pub fn new(
        terms: MarketExerciseTerms<T>,
        fixed_accruals: &[f64],
        floating_accruals: &[f64],
        rights: &[MarketExerciseRight<T>],
    ) -> Result<Self> {
        if fixed_accruals.is_empty() || fixed_accruals.len() != floating_accruals.len() {
            return Err(MarketModelError::Shape);
        }
        if terms.notional.val() <= 0. {
            return Err(MarketModelError::Domain);
        }
        let coupons = fixed_accruals
            .iter()
            .zip(floating_accruals)
            .map(|(&fixed_accrual, &floating_accrual)| ExerciseSwapCoupon {
                notional: terms.notional,
                fixed_rate: terms.strike,
                fixed_accrual,
                floating_accrual,
            })
            .collect();
        Self::from_coupons(
            terms.kind,
            terms.pay_fixed,
            terms.first_reset,
            coupons,
            rights,
        )
    }
    pub fn from_coupons(
        kind: MarketExerciseKind,
        pay_fixed: bool,
        first: usize,
        coupons: Vec<ExerciseSwapCoupon<T>>,
        rights: &[MarketExerciseRight<T>],
    ) -> Result<Self> {
        if coupons.is_empty() {
            return Err(MarketModelError::Shape);
        }
        let end = first
            .checked_add(coupons.len())
            .ok_or(MarketModelError::Index)?;
        if coupons.iter().any(|c| {
            !c.notional.all_lanes_finite()
                || c.notional.val() < 0.
                || !c.fixed_rate.all_lanes_finite()
                || !(c.fixed_accrual > 0.
                    && c.fixed_accrual.is_finite()
                    && c.floating_accrual > 0.
                    && c.floating_accrual.is_finite())
        }) || rights.iter().any(|r| !r.fee.all_lanes_finite())
        {
            return Err(MarketModelError::Domain);
        }
        if rights.windows(2).any(|p| p[0].notice >= p[1].notice)
            || rights
                .iter()
                .any(|r| r.notice > r.effective || !(first..end).contains(&r.effective))
        {
            return Err(MarketModelError::Index);
        }
        Ok(Self {
            kind,
            pay_fixed,
            first,
            coupons,
            rights: rights.to_vec(),
            settlements: vec![],
        })
    }
    pub fn with_settlements(mut self, settlements: Vec<MarketExerciseSettlement>) -> Result<Self> {
        if settlements.len() != self.rights.len() {
            return Err(MarketModelError::Shape);
        }
        if settlements.iter().any(|s| {
            (self.kind != MarketExerciseKind::EnterCash && s.cash != ExercisePayment::AtNotice)
                || [s.fee, s.cash]
                    .iter()
                    .filter_map(|d| d.time())
                    .any(|t| !t.is_finite() || t < 0.)
        }) {
            return Err(MarketModelError::Domain);
        }
        self.settlements = settlements;
        Ok(self)
    }
    fn settlement(&self, r: usize) -> MarketExerciseSettlement {
        self.settlements.get(r).copied().unwrap_or_default()
    }
    /// Validate payment chronology against the actual reset clock before pricing.
    pub fn validate_dates(&self, tenor: &[f64]) -> Result<()> {
        self.validate_tenor(tenor.len().checked_sub(1).ok_or(MarketModelError::Shape)?)?;
        for (r, s) in self.rights.iter().zip(&self.settlements) {
            s.fee.validate(tenor, r.notice)?;
            s.cash.validate(tenor, r.notice)?;
        }
        Ok(())
    }
    pub(super) fn same_exercise_structure(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.pay_fixed == other.pay_fixed
            && self.first == other.first
            && self.coupons.len() == other.coupons.len()
            && self.coupons.iter().zip(&other.coupons).all(|(a, b)| {
                a.fixed_accrual == b.fixed_accrual && a.floating_accrual == b.floating_accrual
            })
            && self.rights.len() == other.rights.len()
            && self
                .rights
                .iter()
                .zip(&other.rights)
                .enumerate()
                .all(|(i, (a, b))| {
                    a.notice == b.notice
                        && a.effective == b.effective
                        && self.settlement(i) == other.settlement(i)
                })
    }
    pub fn rights(&self) -> &[MarketExerciseRight<T>] {
        &self.rights
    }
    pub fn kind(&self) -> MarketExerciseKind {
        self.kind
    }
    pub fn first_reset(&self) -> usize {
        self.first
    }
    pub fn end_reset(&self) -> usize {
        self.first + self.coupons.len()
    }
    pub fn validate_tenor(&self, n: usize) -> Result<()> {
        if self.end_reset() > n {
            Err(MarketModelError::Index)
        } else {
            Ok(())
        }
    }
    pub fn right_at(&self, reset: usize) -> Option<usize> {
        self.rights.binary_search_by_key(&reset, |r| r.notice).ok()
    }

    fn at_reset(&self, path: &MarketModelPath<'_, T>, i: usize) -> Result<()> {
        self.validate_tenor(path.forwards().len())?;
        if i >= path.forwards().len() || path.rate_times()[i] != path.time() {
            return Err(MarketModelError::Index);
        }
        Ok(())
    }
    pub(super) fn period_pv(&self, path: &MarketModelPath<'_, T>, i: usize) -> Result<T> {
        let j = i - self.first_reset();
        let f = path.forwards()[i];
        let coupon = self.coupons[j];
        let k = coupon.fixed_rate;
        let (floating, fixed) = (coupon.floating_accrual, coupon.fixed_accrual);
        // FMA retains the residual of each differently rounded leg. The net
        // is affine in F and K, so lift that primal without losing their jets.
        let fixed_leg = k.val() * fixed;
        let d = f.val().mul_add(floating, -fixed_leg) - k.val().mul_add(fixed, -fixed_leg);
        let net = if d.is_finite() {
            (f - f.val()) * floating - (k - k.val()) * fixed + d
        } else {
            (f - k) * floating + k * (floating - fixed)
        };
        let cash = coupon.notional * if self.pay_fixed { net } else { -net };
        path.cashflow_pv(i + 1, finite(cash)?)
    }
    fn remaining_pv(&self, path: &MarketModelPath<'_, T>, first: usize) -> Result<T> {
        let mut v = T::zero();
        for i in first..self.end_reset() {
            v += self.period_pv(path, i)?;
        }
        finite(v)
    }

    /// The full original swap's realized fixing contribution to time-zero PV,
    /// before any entry or cancellation decision changes entitlement.
    pub fn coupon_pv(&self, path: &MarketModelPath<'_, T>, reset: usize) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.at_reset(path, reset)?;
            if (self.first_reset()..self.end_reset()).contains(&reset) {
                self.period_pv(path, reset)
            } else {
                Ok(T::zero())
            }
        })
    }

    /// Initial swap mark for a cancellable position; entry options own no swap.
    pub fn base_pv(&self, path: &MarketModelPath<'_, T>) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_dates(path.rate_times())?;
            if path.time() != 0. {
                return Err(MarketModelError::Domain);
            }
            if self.kind() == MarketExerciseKind::Cancel {
                self.remaining_pv(path, self.first_reset())
            } else {
                Ok(T::zero())
            }
        })
    }

    /// Incremental value of *electing* right (ordinal in rights()), in the
    /// path's time-zero units. Physical entry adds and cancellation removes
    /// the remaining swap. Cash entry pays its positive intrinsic. All three
    /// deduct the notice fee if elected, even on a forced election.
    pub fn exercise_pv(&self, path: &MarketModelPath<'_, T>, right: usize) -> Result<T> {
        self.election_mark(path, right, false)
    }

    fn election_mark(
        &self,
        path: &MarketModelPath<'_, T>,
        right: usize,
        optional: bool,
    ) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (value, fee) = self.election_components(path, right, optional)?;
            let net = finite(value - fee)?;
            if optional {
                positive_part(net)
            } else {
                Ok(net)
            }
        })
    }
    pub(super) fn exercise_components(
        &self,
        path: &MarketModelPath<'_, T>,
        right: usize,
    ) -> Result<(T, T)> {
        self.election_components(path, right, false)
    }

    fn election_components(
        &self,
        path: &MarketModelPath<'_, T>,
        right: usize,
        optional: bool,
    ) -> Result<(T, T)> {
        let r = self.rights.get(right).ok_or(MarketModelError::Index)?;
        self.at_reset(path, r.notice)?;
        let mark = self.remaining_pv(path, r.effective)?;
        let value = match self.kind() {
            MarketExerciseKind::Cancel => -mark,
            // With a positive fee, (mark⁺−fee)⁺=(mark−fee)⁺; no
            // derivative at the irrelevant inner kink is required.
            MarketExerciseKind::EnterCash if !optional || r.fee.val() <= 0. => positive_part(mark)?,
            _ => mark,
        };
        let settlement = self.settlement(right);
        let value = if settlement.cash != ExercisePayment::AtNotice {
            let notice = path.cashflow_pv(r.notice, T::one())?;
            let ratio = settlement.cash.pv(path, r.notice, T::one())? / notice;
            if ratio.val().is_normal() && ratio.all_lanes_finite() {
                value * ratio
            } else {
                settlement.cash.pv(path, r.notice, value / notice)?
            }
        } else {
            value
        };
        Ok((finite(value)?, settlement.fee.pv(path, r.notice, r.fee)?))
    }

    /// Nonnegative reward for optional stopping, excluding the initial base
    /// swap. A policy which declines exercise has incremental payoff zero.
    pub fn reward(&self, path: &MarketModelPath<'_, T>, right: usize) -> Result<T> {
        self.election_mark(path, right, true)
    }

    pub fn cash_state(&self) -> MarketExerciseCash<'_, T> {
        MarketExerciseCash {
            swap: self,
            next: 0,
            election: None,
            pv: T::zero(),
        }
    }
}

fn positive_part<T: Real>(x: T) -> Result<T> {
    if x.val() == 0. && x.has_nonzero_derivative_lanes() {
        return Err(MarketModelError::UndefinedRisk);
    }
    Ok(if x.val() > 0. { x } else { T::zero() })
}

/// Realized swap cash account. Advance once per successive tenor reset,
/// whether or not a coupon is currently owned. Earlier fixed cash is never
/// reversed by a later exercise, including on its payment date.
#[derive(Clone, Debug)]
pub struct MarketExerciseCash<'a, T: Real = f64> {
    swap: &'a MarketExerciseSwap<T>,
    next: usize,
    election: Option<usize>,
    pv: T,
}
impl<T: Real> MarketExerciseCash<'_, T> {
    pub fn pv(&self) -> T {
        self.pv
    }
    pub fn election(&self) -> Option<usize> {
        self.election
    }
    /// Process notice before the current reset's coupon. Return this event's
    /// time-zero PV contribution; errors leave the account unchanged.
    pub fn step(&mut self, path: &MarketModelPath<'_, T>, reset: usize, elect: bool) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (gross, fee) = self.step_components(path, reset, elect)?;
            Ok(gross - fee)
        })
    }

    pub(super) fn step_components(
        &mut self,
        path: &MarketModelPath<'_, T>,
        reset: usize,
        elect: bool,
    ) -> Result<(T, T)> {
        if reset != self.next {
            return Err(MarketModelError::Index);
        }
        self.swap.at_reset(path, reset)?;
        let mut election = self.election;
        let (mut event, mut fee) = (T::zero(), T::zero());
        if elect {
            if election.is_some() {
                return Err(MarketModelError::Index);
            }
            let j = self.swap.right_at(reset).ok_or(MarketModelError::Index)?;
            election = Some(j);
            (event, fee) = if self.swap.kind() == MarketExerciseKind::EnterCash {
                self.swap.exercise_components(path, j)?
            } else {
                (
                    T::zero(),
                    self.swap
                        .settlement(j)
                        .fee
                        .pv(path, reset, self.swap.rights[j].fee)?,
                )
            };
        }
        let effective = election.map(|j| self.swap.rights[j].effective);
        let owns = match self.swap.kind() {
            MarketExerciseKind::EnterPhysical => effective.is_some_and(|i| reset >= i),
            MarketExerciseKind::Cancel => effective.is_none_or(|i| reset < i),
            MarketExerciseKind::EnterCash => false,
        };
        if owns && (self.swap.first_reset()..self.swap.end_reset()).contains(&reset) {
            event += self.swap.period_pv(path, reset)?;
        }
        let pv = finite(self.pv + finite(event - fee)?)?;
        self.pv = pv;
        self.election = election;
        self.next += 1;
        Ok((event, fee))
    }
}
