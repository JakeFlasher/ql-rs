//! Consolidated Basel III Endgame Pillar-1 ratios.
use crate::liquidity_ratios::{LEVEL2_CAP, LEVEL2B_CAP, capped_level2, lcr_cash_flows, stock_sum};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use std::fmt;
#[derive(Clone, Debug, PartialEq)]
pub enum BaselEndgameError {
    InvalidInput(&'static str),
    NonFinite,
}
impl fmt::Display for BaselEndgameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for BaselEndgameError {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdsSeniority {
    Junior = 0,
    Subordinated = 1,
    Senior = 2,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaselEndgameBranch {
    T0,
    T40,
    T15,
    Both,
}
#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgameSpec<T: Real = f64> {
    pub rwa_standard: T,
    pub rwa_model: T,
    pub tier1_capital: T,
    /// Leverage exposure before the optional derivative set below. When
    /// supplying an all-in measure leave the derivative fields at zero.
    pub total_exposure: T,
    /// Post-haircut liquid assets. This aggregate view assumes no short-term
    /// securities financing or collateral swaps requiring unwind adjustments.
    pub hqla_level1: T,
    pub hqla_level2a: T,
    pub hqla_level2b: T,
    /// Gross 30-day flows after scenario weighting. For a capital-only
    /// calculation leave all three HQLA levels and both flows at zero.
    pub outflows: T,
    /// Eligible inflows before the aggregate 75% cap.
    pub inflows: T,
    /// Available and required stable funding, including any derivative
    /// adjustments and national factors already applied by the caller.
    pub asf: T,
    pub rsf: T,
    /// Negative and positive fair values as unsigned amounts in a single
    /// legally nettable set, before deducting the cash VM below.
    pub derivative_liability: T,
    pub derivative_asset: T,
    /// Eligible cash variation margin, positive when received. Exclude any
    /// posted VM receivable already reflected in this netting calculation
    /// from `total_exposure`.
    pub collateral_vm: T,
    /// LEV30 potential future exposure before alpha, with multiplier one.
    pub pfe: T,
    /// Clearing metadata. Apply any LEV30.26 exemptions before supplying the
    /// set, since client clearing alone does not establish eligibility.
    pub ccp_client_cleared: bool,
    /// Full implementation uses 72.5%. Supply the applicable phase-in value
    /// separately for a transitional calculation.
    pub floor: T,
    /// Scenario hurdle. The default 4% is a configurable assumption.
    pub leverage_min: T,
}
impl<T: Real> BaselEndgameSpec<T> {
    /// LEV30.14–16 derivative exposure for one eligible netting set.
    pub fn derivative_exposure(&self) -> T {
        // A posted margin may offset a large liability exactly. Retain the
        // remaining asset before applying the replacement-cost floor.
        let net = if self.collateral_vm.val() == 0. {
            self.derivative_asset - self.derivative_liability - self.collateral_vm
        } else {
            let one = ScaledJetCoeff::from_f64(1.);
            T::sum_products(&[
                (one, [self.derivative_asset]),
                (-one, [self.derivative_liability]),
                (-one, [self.collateral_vm]),
            ])
        };
        (net.max_val(T::zero()) + self.pfe) * 1.4
    }

    /// Total leverage exposure including the supplied derivative set.
    pub fn leverage_exposure(&self) -> T {
        self.total_exposure + self.derivative_exposure()
    }
}
impl<T: Real> Default for BaselEndgameSpec<T> {
    fn default() -> Self {
        Self {
            rwa_standard: T::zero(),
            rwa_model: T::zero(),
            tier1_capital: T::zero(),
            total_exposure: T::zero(),
            hqla_level1: T::zero(),
            hqla_level2a: T::zero(),
            hqla_level2b: T::zero(),
            outflows: T::zero(),
            inflows: T::zero(),
            asf: T::zero(),
            rsf: T::zero(),
            derivative_liability: T::zero(),
            derivative_asset: T::zero(),
            collateral_vm: T::zero(),
            pfe: T::zero(),
            ccp_client_cleared: false,
            floor: T::from_f64(0.725),
            leverage_min: T::from_f64(0.04),
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgameReport<T: Real = f64> {
    pub rwa_floor: T,
    pub output_floor_binding: bool,
    pub leverage_ratio: T,
    pub leverage_deficit: T,
    pub hqla: T,
    pub lcr: T,
    pub nsfr: T,
    pub nsfr_asset: T,
    pub nsfr_liability: T,
    /// Portfolio search objective. Adds the leverage shortfall to the
    /// Pillar 1 total capital requirement of 8% of floored RWA.
    pub capital_requirement: T,
    pub branch: BaselEndgameBranch,
}
/// LCR30.34–39 candidate HQLA amounts for post-haircut stocks `l*` and
/// signed changes `u*` on unwinding qualifying transactions within 30 days.
#[inline]
pub fn hqla_branches<T: Real>(l1: T, l2a: T, l2b: T, u1: T, u2a: T, u2b: T) -> [T; 4] {
    let adjusted = |x: T, u: T| {
        if x.val() >= -u.val() {
            (x, u)
        } else {
            (T::zero(), T::zero())
        }
    };
    let (x, dx) = adjusted(l1, u1);
    let (a, da) = adjusted(l2a, u2a);
    let carry2a = (-u2a).min_val(l2a);
    let carry2b = (-u2b).min_val(l2b);
    let one = ScaledJetCoeff::from_f64(1.);
    let t0 = T::sum_products(&[(one, [l1]), (one, [l2a]), (one, [l2b])]);
    let [two, three, seventeen] = [2., 3., 17.].map(ScaledJetCoeff::from_f64);
    let t40 = stock_sum(
        [
            (three, l1),
            (two, x),
            (two, dx),
            (three, carry2a),
            (three, carry2b),
        ],
        three,
    );
    let t15 = stock_sum(
        [
            (seventeen, l1),
            (three, x),
            (three, dx),
            (seventeen, l2a),
            (three, a),
            (three, da),
            (seventeen, carry2b),
        ],
        seventeen,
    );
    let tb = T::sum_products(&[
        (one, [l1]),
        (one * 0.25, [x]),
        (one * 0.25, [dx]),
        (one, [l2a]),
        (one, [carry2b]),
    ]);
    [t0, t40, t15, tb]
}
/// Choose the first minimum of the supplied candidate totals. When rounded
/// totals coincide, only the checked calculators have the component balances
/// needed to distinguish a strict constraint from an exact contact.
pub fn hqla_minimax<T: Real>(b: [T; 4]) -> (T, BaselEndgameBranch) {
    let (mut i, mut x) = (0, b[0]);
    for (j, &candidate) in b.iter().enumerate().skip(1) {
        if candidate < x {
            x = candidate;
            i = j
        }
    }
    (
        x.max_val(T::zero()),
        match i {
            0 => BaselEndgameBranch::T0,
            1 => BaselEndgameBranch::T40,
            2 => BaselEndgameBranch::T15,
            _ => BaselEndgameBranch::Both,
        },
    )
}
pub fn try_evaluate_basel_endgame<T: Real>(
    s: &BaselEndgameSpec<T>,
) -> Result<BaselEndgameReport<T>, BaselEndgameError> {
    TapeScope::rollback_on_err(|| try_evaluate_basel_endgame_inner(s))
}

fn try_evaluate_basel_endgame_inner<T: Real>(
    s: &BaselEndgameSpec<T>,
) -> Result<BaselEndgameReport<T>, BaselEndgameError> {
    let non_negative = [
        s.rwa_standard,
        s.rwa_model,
        s.tier1_capital,
        s.total_exposure,
        s.hqla_level1,
        s.hqla_level2a,
        s.hqla_level2b,
        s.outflows,
        s.inflows,
        s.asf,
        s.rsf,
        s.derivative_liability,
        s.derivative_asset,
        s.pfe,
        s.floor,
        s.leverage_min,
    ];
    if !s.collateral_vm.all_lanes_finite() || non_negative.iter().any(|x| !x.all_lanes_finite()) {
        return Err(BaselEndgameError::NonFinite);
    }
    if non_negative.iter().any(|x| x.val() < 0.0) {
        return Err(BaselEndgameError::InvalidInput("negative balance or rate"));
    }
    let floor = s.rwa_standard * s.floor.min_val(T::one());
    let rwa_floor = s.rwa_model.max_val(floor);
    let exp = s.leverage_exposure();
    if !exp.all_lanes_finite() {
        return Err(BaselEndgameError::NonFinite);
    }
    let lev = leverage_ratio(s.tier1_capital, exp);
    let deficit = (s.leverage_min * exp - s.tier1_capital).max_val(T::zero());
    let (_, _, hqla, branch) = capped_level2(
        s.hqla_level1,
        s.hqla_level2a,
        s.hqla_level2b,
        T::from_f64(LEVEL2_CAP),
        T::from_f64(LEVEL2B_CAP),
    );
    let (_, net) = lcr_cash_flows(s.outflows, s.inflows);
    let lcr = if net.val() > 0. {
        hqla / net
    } else if [
        s.outflows,
        s.inflows,
        s.hqla_level1,
        s.hqla_level2a,
        s.hqla_level2b,
    ]
    .iter()
    .all(|v| v.val() == 0.)
    {
        T::zero()
    } else {
        return Err(BaselEndgameError::InvalidInput("zero LCR net outflows"));
    };
    let nsfr_asset = s.rsf;
    let nsfr_liability = s.asf;
    let nsfr = if nsfr_asset.val() > 0. {
        nsfr_liability / nsfr_asset
    } else if nsfr_liability.val() == 0. {
        T::zero()
    } else {
        return Err(BaselEndgameError::InvalidInput(
            "zero NSFR required stable funding",
        ));
    };
    let capital_requirement = rwa_floor * 0.08 + deficit;
    let outputs = [
        rwa_floor,
        lev,
        deficit,
        hqla,
        lcr,
        nsfr,
        nsfr_asset,
        nsfr_liability,
        capital_requirement,
    ];
    if outputs.iter().any(|x| !x.all_lanes_finite()) {
        return Err(BaselEndgameError::NonFinite);
    }
    Ok(BaselEndgameReport {
        rwa_floor,
        output_floor_binding: s.rwa_model.val() < floor.val(),
        leverage_ratio: lev,
        leverage_deficit: deficit,
        hqla,
        lcr,
        nsfr,
        nsfr_asset,
        nsfr_liability,
        capital_requirement,
        branch,
    })
}

pub fn evaluate_basel_endgame<T: Real>(s: &BaselEndgameSpec<T>) -> BaselEndgameReport<T> {
    try_evaluate_basel_endgame(s).unwrap_or_else(|_| BaselEndgameReport {
        rwa_floor: T::zero(),
        output_floor_binding: false,
        leverage_ratio: T::zero(),
        leverage_deficit: T::zero(),
        hqla: T::zero(),
        lcr: T::zero(),
        nsfr: T::zero(),
        nsfr_asset: T::zero(),
        nsfr_liability: T::zero(),
        capital_requirement: T::zero(),
        branch: BaselEndgameBranch::T0,
    })
}

pub fn output_floor_rwa<T: Real>(standard: T, model: T, floor: T) -> T {
    model.max_val(standard * floor.max_val(T::zero()).min_val(T::one()))
}
pub fn leverage_ratio<T: Real>(tier1: T, exposure: T) -> T {
    if exposure.val() > 0.0 {
        tier1 / exposure
    } else {
        T::zero()
    }
}
