//! Checked Basel III liquidity ratios.
//!
//! The LCR defaults follow LCR30 and LCR40. The caller supplies eligible
//! balances and the applicable NSF30 asset and liability factors. National
//! classification rules and supervisory applicability remain caller inputs.

use crate::basel_endgame::BaselEndgameBranch;
use ql_ad::{Dual, RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff};
use thiserror::Error;

pub(crate) const LEVEL2_CAP: f64 = 0.40;
pub(crate) const LEVEL2B_CAP: f64 = 0.15;

/// Validation failures at the liquidity-ratio service boundary.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum LiquidityRatioError {
    #[error("non-finite liquidity input: {0}")]
    NonFinite(&'static str),
    #[error("negative liquidity input: {0}")]
    Negative(&'static str),
    #[error("invalid factor (must lie in [0,1]): {0}")]
    InvalidFactor(&'static str),
    #[error("invalid cap (must lie in [0,1)): {0}")]
    InvalidCap(&'static str),
    #[error("liquidity ratio floor must be finite and non-negative")]
    InvalidFloor,
    #[error("zero denominator: {0}")]
    ZeroDenominator(&'static str),
}

/// Basel LCR HQLA inputs.  Haircuts are configurable so national
/// discretions and asset-specific classifications are not hidden in code.
/// Basel defaults are 0% for level 1, 15% for level 2A and 50% for the
/// commonly used level 2B corporate/equity bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct LcrHqlaSpec<T: Real = f64> {
    pub level1: T,
    pub level2a: T,
    pub level2b: T,
    pub level1_haircut: T,
    pub level2a_haircut: T,
    pub level2b_haircut: T,
}

impl<T: Real> LcrHqlaSpec<T> {
    pub fn basel(level1: T, level2a: T, level2b: T) -> Self {
        Self {
            level1,
            level2a,
            level2b,
            level1_haircut: T::zero(),
            level2a_haircut: T::from_f64(0.15),
            level2b_haircut: T::from_f64(0.50),
        }
    }
}

/// Basel LCR without unwind adjustments. Supply eligible holdings before
/// haircuts and 30-day flows after applying the scenario rates. Exclude
/// inflows already represented in HQLA (LCR40.4). The calculator applies
/// the aggregate inflow cap. Use a single currency and consistent units.
#[derive(Clone, Debug, PartialEq)]
pub struct LcrSpec<T: Real = f64> {
    pub hqla: LcrHqlaSpec<T>,
    pub gross_outflows: T,
    pub contractual_inflows: T,
    /// Total level-2 cap, normally 40% under Basel LCR30.35.
    pub level2_cap: T,
    /// Level-2B sub-cap, normally 15% under Basel LCR30.36.
    pub level2b_cap: T,
    pub floor: T,
}

impl<T: Real> LcrSpec<T> {
    pub fn basel(hqla: LcrHqlaSpec<T>, gross_outflows: T, contractual_inflows: T) -> Self {
        Self {
            hqla,
            gross_outflows,
            contractual_inflows,
            level2_cap: T::from_f64(LEVEL2_CAP),
            level2b_cap: T::from_f64(LEVEL2B_CAP),
            floor: T::one(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LcrReport<T: Real = f64> {
    pub adjusted_level1: T,
    pub adjusted_level2a: T,
    pub adjusted_level2b: T,
    pub capped_level2a: T,
    pub capped_level2b: T,
    pub hqla: T,
    pub eligible_inflows: T,
    pub net_cash_outflows: T,
    pub ratio: T,
    pub floor: T,
    pub floor_breached: bool,
}

fn validate_nonnegative<T: Real>(x: T, name: &'static str) -> Result<(), LiquidityRatioError> {
    if !x.all_lanes_finite() {
        Err(LiquidityRatioError::NonFinite(name))
    } else if x.val() < 0.0 {
        Err(LiquidityRatioError::Negative(name))
    } else {
        Ok(())
    }
}

fn validate_factor<T: Real>(x: T, name: &'static str) -> Result<(), LiquidityRatioError> {
    if !x.all_lanes_finite() {
        Err(LiquidityRatioError::NonFinite(name))
    } else if !(0.0..=1.0).contains(&x.val()) {
        Err(LiquidityRatioError::InvalidFactor(name))
    } else {
        Ok(())
    }
}

fn validate_cap<T: Real>(x: T, name: &'static str) -> Result<(), LiquidityRatioError> {
    if !x.all_lanes_finite() {
        Err(LiquidityRatioError::NonFinite(name))
    } else if !(0.0..1.0).contains(&x.val()) {
        Err(LiquidityRatioError::InvalidCap(name))
    } else {
        Ok(())
    }
}

/// Evaluate the checked Basel LCR.
pub fn try_evaluate_lcr<T: Real>(s: &LcrSpec<T>) -> Result<LcrReport<T>, LiquidityRatioError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_lcr_inner(s))
}

pub(crate) fn lcr_cash_flows<T: Real>(outflows: T, inflows: T) -> (T, T) {
    // LCR40.1 caps inflows at 75%. Compare before rounding and leave
    // exactly one quarter of gross outflows on the capped branch.
    let (out, incoming) = (outflows.val(), inflows.val());
    let limit = out * 0.75;
    let w = ScaledJetCoeff::from_f64;
    if incoming > limit
        || (incoming == limit && out != 0. && slack([(w(3.), out), (w(-4.), incoming)]) < 0.)
    {
        (outflows * 0.75, outflows * 0.25)
    } else {
        (inflows, outflows - inflows)
    }
}

// A stock amount is a linear map. Contract the same rational weights
// with balances and with risk lanes, rounding once after all offsets.
pub(crate) fn stock_sum<T: Real, const N: usize>(
    terms: [(ScaledJetCoeff, T); N],
    denominator: ScaledJetCoeff,
) -> T {
    // Keep a common divisor until the signed legs cancel. The 64-bit
    // divisor is exact for Basel fractions and ordinary custom limits.
    let radix = (1_u128 << 64) as f64;
    let low = denominator.lo * radix;
    let d = ((denominator.hi * radix) as i128 + low as i128) as u64;
    let ratio = |n: ScaledJetCoeff| RationalJetCoeff::new(n.scale_exp2(64 - denominator.exp2), d);
    let mut weights = [RationalJet2Term::zero(); 2];
    weights[0].grad = terms.map(|(w, _)| ratio(w));
    // For a finer custom limit, 1/(D+r) = (1 - r/(D+r))/D.
    let linear = if low.fract() == 0. {
        &weights[..1]
    } else {
        let residual = ScaledJetCoeff::from_f64(low.fract()).scale_exp2(denominator.exp2 - 64);
        let correction = -residual / denominator;
        weights[1].grad = terms.map(|(w, _)| ratio(w * correction));
        &weights[..]
    };
    let balances = terms.map(|(_, x)| x);
    let direction = balances.map(|x| Dual {
        val: 0.,
        d: [x.val()],
    });
    let value = Dual::lift_jet2_rational_terms(&direction, 0., linear).d[0];
    T::lift_jet2_rational_terms(&balances, value, linear)
}

// Return the cap and its complement in common units. Preserve the exact
// regulatory fractions on both sides of a contact.
fn cap_parts(rate: f64) -> (ScaledJetCoeff, ScaledJetCoeff) {
    let w = ScaledJetCoeff::from_f64;
    match rate {
        LEVEL2_CAP => (w(2.), w(3.)),
        LEVEL2B_CAP => (w(3.), w(17.)),
        _ => (w(rate), w(1.) - w(rate)),
    }
}

// A custom cap can leave a strict residual smaller than the minimum
// subnormal. Only its sign matters for routing exposure and risk.
fn slack<const N: usize>(terms: [(ScaledJetCoeff, f64); N]) -> f64 {
    let at = |shift| f64::sum_products(&terms.map(|(w, x)| (w.scale_exp2(shift), [x])));
    let margin = at(0);
    if margin == 0. { at(1074) } else { margin }
}

/// LCR30.35–36 with no outstanding unwind adjustments. Keep the higher
/// quality 2A balance first. Exact ties favour the uncapped stock, then T40.
pub(crate) fn capped_level2<T: Real>(
    l1: T,
    a: T,
    b: T,
    level2_cap: T,
    level2b_cap: T,
) -> (T, T, T, BaselEndgameBranch) {
    let (p, r) = cap_parts(level2_cap.val());
    let (q, s) = cap_parts(level2b_cap.val());
    let (x, y, z) = (l1.val(), a.val(), b.val());
    // Strict inequalities survive rounding here because 1.5 is exact
    // and 17/3 rounds upward. Resolve close or custom limits by the gaps.
    let within = level2_cap.val() == LEVEL2_CAP
        && level2b_cap.val() == LEVEL2B_CAP
        && y + z < x / 1.5
        && z * (17. / 3.) < x + y;
    if (y == 0. && z == 0.)
        || within
        || (slack([(p, x), (-r, y), (-r, z)]) >= 0. && slack([(q, x), (q, y), (-s, z)]) >= 0.)
    {
        let one = ScaledJetCoeff::from_f64(1.);
        let stock = T::sum_products(&[(one, [l1]), (one, [a]), (one, [b])]);
        return (a, b, stock, BaselEndgameBranch::T0);
    }
    // Compare (L1 / (1 - cap)) and ((L1 + A) / (1 - subcap)).
    let total = (p + r) * s;
    let sub = (q + s) * r;
    let combined = slack([(total, x), (-sub, x), (-sub, y)]) <= 0.;
    let (num, rest, cap, branch) = if combined {
        (p, r, level2_cap, BaselEndgameBranch::T40)
    } else {
        (q, s, level2b_cap, BaselEndgameBranch::T15)
    };
    let amount = |x_weight, a_weight| stock_sum([(x_weight, l1), (a_weight, a)], rest);
    let zero = ScaledJetCoeff::ZERO;
    let nominal = amount(num + rest, if combined { zero } else { num + rest });
    // The active correction H(c) - H(c0) = H(c0) (c - c0) / (1 - c)
    // is common to the stock and the marginal bucket.
    let adjustment = nominal * (cap - cap.val()) / (T::one() - cap);
    let stock = nominal + adjustment;
    let a_exceeds_cap = combined && slack([(p, x), (-r, y)]) < 0.;
    // Room for B is either p/r * L1 - A or q/s * (L1 + A).
    let weight = if a_exceeds_cap {
        zero
    } else if combined {
        -rest
    } else {
        num
    };
    let room = amount(num, weight) + adjustment;
    if a_exceeds_cap {
        (room, T::zero(), stock, branch)
    } else {
        (a, room, stock, branch)
    }
}

fn try_evaluate_lcr_inner<T: Real>(s: &LcrSpec<T>) -> Result<LcrReport<T>, LiquidityRatioError> {
    for (value, name) in [
        (s.hqla.level1, "level1"),
        (s.hqla.level2a, "level2a"),
        (s.hqla.level2b, "level2b"),
        (s.gross_outflows, "gross_outflows"),
        (s.contractual_inflows, "contractual_inflows"),
    ] {
        validate_nonnegative(value, name)?;
    }
    for (value, name) in [
        (s.hqla.level1_haircut, "level1_haircut"),
        (s.hqla.level2a_haircut, "level2a_haircut"),
        (s.hqla.level2b_haircut, "level2b_haircut"),
    ] {
        validate_factor(value, name)?;
    }
    validate_cap(s.level2_cap, "level2_cap")?;
    validate_cap(s.level2b_cap, "level2b_cap")?;
    if !s.floor.all_lanes_finite() || s.floor.val() < 0.0 {
        return Err(LiquidityRatioError::InvalidFloor);
    }
    if s.gross_outflows.val() <= 0.0 {
        return Err(LiquidityRatioError::ZeroDenominator("gross_outflows"));
    }

    let one = T::one();
    let l1 = s.hqla.level1 * (one - s.hqla.level1_haircut);
    let l2a = s.hqla.level2a * (one - s.hqla.level2a_haircut);
    let l2b = s.hqla.level2b * (one - s.hqla.level2b_haircut);

    let (used_a, used_b, hqla, _) = capped_level2(l1, l2a, l2b, s.level2_cap, s.level2b_cap);

    let (eligible_inflows, net_cash_outflows) =
        lcr_cash_flows(s.gross_outflows, s.contractual_inflows);
    if net_cash_outflows.val() <= 0.0 {
        return Err(LiquidityRatioError::ZeroDenominator("net_cash_outflows"));
    }
    let ratio = hqla / net_cash_outflows;
    let report = LcrReport {
        adjusted_level1: l1,
        adjusted_level2a: l2a,
        adjusted_level2b: l2b,
        capped_level2a: used_a,
        capped_level2b: used_b,
        hqla,
        eligible_inflows,
        net_cash_outflows,
        ratio,
        floor: s.floor,
        floor_breached: ratio.val() < s.floor.val(),
    };
    if [
        report.adjusted_level1,
        report.adjusted_level2a,
        report.adjusted_level2b,
        report.capped_level2a,
        report.capped_level2b,
        report.hqla,
        report.eligible_inflows,
        report.net_cash_outflows,
        report.ratio,
        report.floor,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(LiquidityRatioError::NonFinite("LCR result"));
    }
    Ok(report)
}

/// Amount/factor pair used by the NSFR available- and required-funding sums.
#[derive(Clone, Debug, PartialEq)]
pub struct NsfrBucket<T: Real = f64> {
    pub amount: T,
    pub factor: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NsfrSpec<T: Real = f64> {
    pub available_stable_funding: Vec<NsfrBucket<T>>,
    pub required_stable_funding: Vec<NsfrBucket<T>>,
    pub floor: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NsfrReport<T: Real = f64> {
    pub available_stable_funding: T,
    pub required_stable_funding: T,
    pub ratio: T,
    pub floor: T,
    pub floor_breached: bool,
}

/// Evaluate ASF/RSF using the one-year funding factors in NSF30.6 and
/// NSF30.15. Include off-balance-sheet exposures in RSF. Use a floor of
/// 1.0 for the 100% benchmark in NSF20.2.
pub fn try_evaluate_nsfr<T: Real>(s: &NsfrSpec<T>) -> Result<NsfrReport<T>, LiquidityRatioError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_nsfr_inner(s))
}

fn try_evaluate_nsfr_inner<T: Real>(s: &NsfrSpec<T>) -> Result<NsfrReport<T>, LiquidityRatioError> {
    if !s.floor.all_lanes_finite() || s.floor.val() < 0.0 {
        return Err(LiquidityRatioError::InvalidFloor);
    }
    let sum = |buckets: &[NsfrBucket<T>], side: &'static str| -> Result<T, LiquidityRatioError> {
        let mut terms = Vec::with_capacity(buckets.len());
        for b in buckets {
            validate_nonnegative(b.amount, side)?;
            validate_factor(b.factor, side)?;
            terms.push((ScaledJetCoeff::from_f64(1.), [b.amount, b.factor]));
        }
        // Small buckets can collectively decide the 100% threshold.
        Ok(T::sum_products(&terms))
    };
    let asf = sum(&s.available_stable_funding, "ASF bucket")?;
    let rsf = sum(&s.required_stable_funding, "RSF bucket")?;
    if rsf.val() <= 0.0 {
        return Err(LiquidityRatioError::ZeroDenominator(
            "required_stable_funding",
        ));
    }
    let ratio = asf / rsf;
    let report = NsfrReport {
        available_stable_funding: asf,
        required_stable_funding: rsf,
        ratio,
        floor: s.floor,
        floor_breached: ratio.val() < s.floor.val(),
    };
    if [
        report.available_stable_funding,
        report.required_stable_funding,
        report.ratio,
        report.floor,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(LiquidityRatioError::NonFinite("NSFR result"));
    }
    Ok(report)
}
