//! Consolidated Basel III Endgame Pillar-1 ratios.
use ql_ad::{Real, TapeScope};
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
    pub total_exposure: T,
    pub hqla_level1: T,
    pub hqla_level2a: T,
    pub hqla_level2b: T,
    pub outflows: T,
    pub inflows: T,
    pub asf: T,
    pub rsf: T,
    pub derivative_liability: T,
    pub derivative_asset: T,
    pub collateral_vm: T,
    pub pfe: T,
    pub ccp_client_cleared: bool,
    pub floor: T,
    pub leverage_min: T,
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
    pub capital_requirement: T,
    pub branch: BaselEndgameBranch,
}
#[inline]
pub fn hqla_branches<T: Real>(l1: T, l2a: T, l2b: T, u1: T, u2a: T, u2b: T) -> [T; 4] {
    let mn = |x: T, y: T| x.min_val(y);
    let t0 = l1 + l2a + l2b;
    let t40 = l1 + (l1 + u1).max_val(T::zero()) * 2.0 / 3.0 + mn(l2a, -u2a) + mn(l2b, -u2b);
    let t15 = l1
        + (l1 + u1).max_val(T::zero()) * 3.0 / 17.0
        + l2a
        + (l2a + u2a).max_val(T::zero()) * 3.0 / 17.0
        + mn(l2b, -u2b);
    let tb = l1 + (l1 + u1).max_val(T::zero()) * 0.25 + l2a + mn(l2b, -u2b);
    [t0, t40, t15, tb]
}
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
    let all_inputs = [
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
        s.collateral_vm,
        s.pfe,
        s.floor,
        s.leverage_min,
    ];
    if all_inputs.iter().any(|x| !x.all_lanes_finite()) {
        return Err(BaselEndgameError::NonFinite);
    }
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
    if non_negative.iter().any(|x| x.val() < 0.0) {
        return Err(BaselEndgameError::InvalidInput("negative balance or rate"));
    }
    let floor = s.floor.max_val(T::zero()).min_val(T::one());
    let rwa_floor = s.rwa_model.max_val(s.rwa_standard * floor);
    let exp =
        s.total_exposure + s.pfe + (s.derivative_liability - s.derivative_asset).max_val(T::zero());
    let lev = if exp.val() > 0.0 {
        s.tier1_capital / exp
    } else {
        T::zero()
    };
    let deficit = (s.leverage_min * exp - s.tier1_capital).max_val(T::zero());
    let br = hqla_branches(
        s.hqla_level1,
        s.hqla_level2a,
        s.hqla_level2b,
        s.outflows,
        (s.outflows * 0.1 - s.inflows * 0.4).max_val(T::zero()),
        (s.outflows * 0.05 - s.inflows * 0.2).max_val(T::zero()),
    );
    let (hqla, branch) = hqla_minimax(br);
    let net = (s.outflows - s.inflows.min_val(s.outflows * 0.75)).max_val(T::from_f64(1e-14));
    let lcr = hqla / net;
    let nsfr_asset = s.rsf;
    let nsfr_liability = s.asf;
    let nsfr = if nsfr_asset.val() > 0.0 {
        nsfr_liability / nsfr_asset
    } else {
        T::zero()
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
        output_floor_binding: s.rwa_model < s.rwa_standard * floor,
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
