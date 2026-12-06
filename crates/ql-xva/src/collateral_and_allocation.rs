//! Pathwise CSA collateral account ledger (`orea/aggregation/collateralaccount.hpp`)
//! and netting-set XVA allocation engine (`orea/aggregation/exposureallocator.hpp`
//! and `nettedexposurecalculator.cpp`).

use crate::cube::{CubeError, NpvCube};
use crate::metrics::{BilateralFundingSpec, BilateralXvaReport, XvaCloseOutConvention};
use ql_ad::Real;
use thiserror::Error;

/// Errors returned by CSA collateral simulation and netting-set XVA allocation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CollateralAllocationError {
    #[error(transparent)]
    Cube(#[from] CubeError),
    #[error("invalid collateral configuration: {0}")]
    InvalidCollateralConfig(String),
    #[error("invalid XVA allocation inputs: {0}")]
    InvalidAllocationInput(String),
    #[error("non-finite value encountered: {0}")]
    NonFiniteValue(String),
}

/// Margin-period-of-risk settlement lag symmetry mode (matching ORE `CollateralExposureHelper`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CollateralLagMode {
    /// Both call (`amount > 0`) and post (`amount < 0`) settle after `settlement_lag_years`.
    #[default]
    Symmetric,
    /// Counterparty calls (`amount > 0`) suffer the lag; our posts (`amount < 0`) settle immediately.
    AsymmetricCva,
    /// Counterparty calls settle immediately; our posts suffer the lag.
    AsymmetricDva,
    /// All margin calls settle immediately with zero lag.
    NoLag,
}

/// Pending collateral transfer queued in the CSA ledger until `pay_time`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarginCall<T: Real = f64> {
    /// Signed transfer amount (`+` = call received from counterparty, `-` = post delivered to counterparty).
    pub amount: T,
    /// Simulation time (years) when the margin call was issued.
    pub request_time: f64,
    /// Settlement time (years) when the transfer enters the collateral balance.
    pub pay_time: f64,
}

/// Pathwise CSA collateral account specification.
#[derive(Clone, Debug, PartialEq)]
pub struct CollateralAccountConfig<T: Real = f64> {
    /// Initial variation-margin balance $C_0$ (`+` held by us, `-` posted by us).
    pub initial_balance: T,
    /// Counterparty threshold $H_{\text{call}} \ge 0$ before calling collateral.
    pub threshold_call: T,
    /// Own threshold $H_{\text{post}} \ge 0$ before posting collateral.
    pub threshold_post: T,
    /// Minimum transfer amount $\mathrm{MTA}_{\text{call}} \ge 0$ for incoming calls.
    pub mta_call: T,
    /// Minimum transfer amount $\mathrm{MTA}_{\text{post}} \ge 0$ for outgoing posts.
    pub mta_post: T,
    /// Independent amount held $\mathrm{IA}$ (`+` held from counterparty, `-` posted by us).
    pub independent_amount: T,
    /// Margin-call evaluation stride in cube time steps (`>= 1`; `1` = evaluate every step).
    pub margin_call_step_stride: usize,
    /// Margin settlement lag $\Delta t_{\text{mpor}} \ge 0$ in years.
    pub settlement_lag_years: f64,
    /// Continuous collateral accrual rate applied over settled holding intervals.
    pub accrual_rate: T,
    /// Settlement lag convention.
    pub lag_mode: CollateralLagMode,
}

impl<T: Real> CollateralAccountConfig<T> {
    /// Constructs a zero-threshold, zero-MTA bilateral VM CSA with the supplied settlement lag.
    pub fn zero_threshold(settlement_lag_years: f64) -> Self {
        Self {
            initial_balance: T::zero(),
            threshold_call: T::zero(),
            threshold_post: T::zero(),
            mta_call: T::zero(),
            mta_post: T::zero(),
            independent_amount: T::zero(),
            margin_call_step_stride: 1,
            settlement_lag_years,
            accrual_rate: T::zero(),
            lag_mode: CollateralLagMode::Symmetric,
        }
    }

    pub fn with_initial_balance(mut self, initial_balance: T) -> Self {
        self.initial_balance = initial_balance;
        self
    }

    pub fn with_thresholds(mut self, threshold_call: T, threshold_post: T) -> Self {
        self.threshold_call = threshold_call;
        self.threshold_post = threshold_post;
        self
    }

    pub fn with_mtas(mut self, mta_call: T, mta_post: T) -> Self {
        self.mta_call = mta_call;
        self.mta_post = mta_post;
        self
    }

    pub fn with_independent_amount(mut self, independent_amount: T) -> Self {
        self.independent_amount = independent_amount;
        self
    }

    pub fn with_step_stride(mut self, stride: usize) -> Self {
        self.margin_call_step_stride = stride;
        self
    }

    pub fn with_accrual_rate(mut self, accrual_rate: T) -> Self {
        self.accrual_rate = accrual_rate;
        self
    }

    pub fn with_lag_mode(mut self, lag_mode: CollateralLagMode) -> Self {
        self.lag_mode = lag_mode;
        self
    }
}

/// Output of [`simulate_collateral_account_cube`].
#[derive(Clone, Debug, PartialEq)]
pub struct CollateralAccountSimulation<T: Real = f64> {
    /// Pathwise settled collateral balance cube $C(t_k, \omega)$.
    pub collateral_cube: NpvCube<T>,
    /// Pathwise collateralized exposure cube $V_{\text{NS}}(t_k, \omega) - C(t_k, \omega)$.
    pub collateralized_exposure_cube: NpvCube<T>,
    /// Expected collateral balance profile `[ns][time_idx]`.
    pub expected_collateral_balance: Vec<Vec<T>>,
    /// Expected positive collateralized exposure profile `[ns][time_idx]`.
    pub expected_positive_exposure: Vec<Vec<T>>,
    /// Expected negative collateralized exposure magnitude $\mathbb{E}[\max(-E, 0)]$ `[ns][time_idx]`.
    pub expected_negative_exposure: Vec<Vec<T>>,
}

#[inline]
fn abs_ad<T: Real>(x: T) -> T {
    if x.val() >= 0.0 { x } else { -x }
}

fn validate_cube<T: Real>(cube: &NpvCube<T>, label: &str) -> Result<(), CollateralAllocationError> {
    if cube.n_netting_sets == 0 || cube.n_paths == 0 {
        return Err(CollateralAllocationError::Cube(CubeError::InvalidPathCount));
    }
    if cube.times.is_empty()
        || cube.times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || cube.times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(CollateralAllocationError::Cube(CubeError::InvalidTimeGrid));
    }
    let expected = cube
        .n_netting_sets
        .checked_mul(cube.times.len())
        .and_then(|x| x.checked_mul(cube.n_paths))
        .ok_or(CollateralAllocationError::Cube(
            CubeError::DimensionOverflow,
        ))?;
    if cube.data.len() != expected {
        return Err(CollateralAllocationError::InvalidAllocationInput(format!(
            "{label} data length {} does not match shape ({}, {}, {})",
            cube.data.len(),
            cube.n_netting_sets,
            cube.times.len(),
            cube.n_paths
        )));
    }
    if cube.data.iter().any(|x| !x.all_lanes_finite()) {
        return Err(CollateralAllocationError::NonFiniteValue(format!(
            "{label} contains non-finite entries"
        )));
    }
    Ok(())
}

fn validate_collateral_config<T: Real>(
    cfg: &CollateralAccountConfig<T>,
) -> Result<(), CollateralAllocationError> {
    let fields = [
        ("initial_balance", cfg.initial_balance),
        ("threshold_call", cfg.threshold_call),
        ("threshold_post", cfg.threshold_post),
        ("mta_call", cfg.mta_call),
        ("mta_post", cfg.mta_post),
        ("independent_amount", cfg.independent_amount),
        ("accrual_rate", cfg.accrual_rate),
    ];
    for (name, val) in fields {
        if !val.all_lanes_finite() {
            return Err(CollateralAllocationError::NonFiniteValue(format!(
                "collateral config {name}"
            )));
        }
    }
    if cfg.threshold_call.val() < 0.0 || cfg.threshold_post.val() < 0.0 {
        return Err(CollateralAllocationError::InvalidCollateralConfig(
            "call and post thresholds must be non-negative".into(),
        ));
    }
    if cfg.mta_call.val() < 0.0 || cfg.mta_post.val() < 0.0 {
        return Err(CollateralAllocationError::InvalidCollateralConfig(
            "call and post MTAs must be non-negative".into(),
        ));
    }
    if cfg.margin_call_step_stride == 0 {
        return Err(CollateralAllocationError::InvalidCollateralConfig(
            "margin_call_step_stride must be >= 1".into(),
        ));
    }
    if !cfg.settlement_lag_years.is_finite() || cfg.settlement_lag_years < 0.0 {
        return Err(CollateralAllocationError::InvalidCollateralConfig(
            "settlement_lag_years must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

/// Computes target Credit Support Amount (ORE `CollateralExposureHelper::creditSupportAmount`).
#[inline]
fn credit_support_amount<T: Real>(mtm: T, cfg: &CollateralAccountConfig<T>) -> T {
    let x = mtm + cfg.independent_amount;
    if x.val() >= 0.0 {
        let excess = x - cfg.threshold_call;
        if excess.val() > 0.0 {
            excess
        } else {
            T::zero()
        }
    } else {
        let excess = x + cfg.threshold_post;
        if excess.val() < 0.0 {
            excess
        } else {
            T::zero()
        }
    }
}

/// Simulates the pathwise CSA collateral balance ledger $C(t_k, \omega)$ and
/// collateralized exposure cube $V_{\text{NS}}(t_k, \omega) - C(t_k, \omega)$ over `cube`.
///
/// At each simulation step $t_k$:
/// 1. Pending [`MarginCall`]s with $t_{\text{pay}} \le t_k$ are settled in ascending pay-time order
///    (with continuous accrual over sub-intervals when `accrual_rate != 0`).
/// 2. If `k % margin_call_step_stride == 0`, the CSA shortfall $\Delta = \mathrm{CSA}(V) - C - O$
///    (where $O$ is the sum of unsettled open calls) is tested against $\mathrm{MTA}_{\text{call}}$
///    or $\mathrm{MTA}_{\text{post}}$; qualifying transfers settle immediately when
///    $t_{\text{pay}} \le t_k$ or enter the pending queue until $t_{\text{pay}} = t_k + \Delta t_{\text{mpor}}$.
pub fn simulate_collateral_account_cube<T: Real>(
    cube: &NpvCube<T>,
    config: &CollateralAccountConfig<T>,
) -> Result<CollateralAccountSimulation<T>, CollateralAllocationError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_cube(cube, "input NPV cube")?;
        validate_collateral_config(config)?;

        let n_ns = cube.n_netting_sets;
        let nt = cube.times.len();
        let np = cube.n_paths;
        let inv_np = T::from_f64(1.0 / np as f64);
        let apply_accrual =
            config.accrual_rate.val() != 0.0 || config.accrual_rate.has_nonzero_derivative_lanes();

        let mut collateral_cube = NpvCube::<T>::try_new(n_ns, cube.times.clone(), np)?;
        let mut exposure_cube = NpvCube::<T>::try_new(n_ns, cube.times.clone(), np)?;
        let mut expected_collateral = vec![vec![T::zero(); nt]; n_ns];
        let mut expected_epe = vec![vec![T::zero(); nt]; n_ns];
        let mut expected_ene = vec![vec![T::zero(); nt]; n_ns];

        let mut pending: Vec<MarginCall<T>> = Vec::new();
        let lag = match config.lag_mode {
            CollateralLagMode::NoLag => 0.0,
            _ => config.settlement_lag_years,
        };

        for ns in 0..n_ns {
            for p in 0..np {
                let mut balance = config.initial_balance;
                let mut cur_t = 0.0_f64;
                pending.clear();

                for (k, &t_k) in cube.times.iter().enumerate() {
                    let tol = 1e-12 * (1.0 + t_k.abs());

                    // 1. Settle all pending margin calls whose pay_time <= t_k.
                    let mut settled_count = 0usize;
                    while settled_count < pending.len()
                        && pending[settled_count].pay_time <= t_k + tol
                    {
                        let mc = pending[settled_count];
                        let pay_t = mc.pay_time.max(cur_t);
                        if apply_accrual && pay_t > cur_t {
                            balance *= (config.accrual_rate * T::from_f64(pay_t - cur_t)).exp();
                        }
                        balance += mc.amount;
                        cur_t = pay_t;
                        settled_count += 1;
                    }
                    if settled_count > 0 {
                        pending.drain(..settled_count);
                    }

                    // 2. Accrue settled balance up to t_k.
                    if apply_accrual && t_k > cur_t {
                        balance *= (config.accrual_rate * T::from_f64(t_k - cur_t)).exp();
                    }
                    cur_t = t_k;

                    // 3. Evaluate new margin call on eligible call steps.
                    let v = cube.time_slice(ns, k)[p];
                    if k % config.margin_call_step_stride == 0 {
                        let csa_target = credit_support_amount(v, config);
                        let open_sum = pending.iter().fold(T::zero(), |acc, mc| acc + mc.amount);
                        let shortfall = csa_target - balance - open_sum;
                        let mta = if shortfall.val() >= 0.0 {
                            config.mta_call
                        } else {
                            config.mta_post
                        };
                        let abs_sf = abs_ad(shortfall);
                        let triggers = abs_sf.val() >= mta.val()
                            && (abs_sf.val() > 0.0
                                || (mta.val() == 0.0 && shortfall.has_nonzero_derivative_lanes()));
                        if triggers {
                            let call_lag = match config.lag_mode {
                                CollateralLagMode::NoLag => 0.0,
                                CollateralLagMode::Symmetric => lag,
                                CollateralLagMode::AsymmetricCva => {
                                    if shortfall.val() > 0.0 {
                                        lag
                                    } else {
                                        0.0
                                    }
                                }
                                CollateralLagMode::AsymmetricDva => {
                                    if shortfall.val() < 0.0 {
                                        lag
                                    } else {
                                        0.0
                                    }
                                }
                            };
                            let pay_time = t_k + call_lag;
                            if pay_time <= t_k + tol {
                                balance += shortfall;
                            } else {
                                let pos = pending.partition_point(|mc| mc.pay_time <= pay_time);
                                pending.insert(
                                    pos,
                                    MarginCall {
                                        amount: shortfall,
                                        request_time: t_k,
                                        pay_time,
                                    },
                                );
                            }
                        }
                    }

                    // 4. Record settled collateral balance and collateralized exposure.
                    let exp = v - balance;
                    collateral_cube.set(ns, k, p, balance);
                    exposure_cube.set(ns, k, p, exp);
                    expected_collateral[ns][k] += balance;
                    if exp.val() > 0.0 {
                        expected_epe[ns][k] += exp;
                    } else if exp.val() < 0.0 {
                        expected_ene[ns][k] -= exp;
                    }
                }
            }

            for k in 0..nt {
                expected_collateral[ns][k] *= inv_np;
                expected_epe[ns][k] *= inv_np;
                expected_ene[ns][k] *= inv_np;
            }
        }

        if collateral_cube.data.iter().any(|x| !x.all_lanes_finite())
            || exposure_cube.data.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(CollateralAllocationError::NonFiniteValue(
                "collateral simulation produced non-finite values".into(),
            ));
        }

        Ok(CollateralAccountSimulation {
            collateral_cube,
            collateralized_exposure_cube: exposure_cube,
            expected_collateral_balance: expected_collateral,
            expected_positive_exposure: expected_epe,
            expected_negative_exposure: expected_ene,
        })
    })
}

/// Nets multi-trade single-slice cubes into a single netting-set cube and simulates
/// its CSA collateral account ledger via [`simulate_collateral_account_cube`].
pub fn simulate_collateral_account_from_trade_cubes<T: Real>(
    trade_cubes: &[NpvCube<T>],
    config: &CollateralAccountConfig<T>,
) -> Result<CollateralAccountSimulation<T>, CollateralAllocationError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let netted = net_trade_cubes(trade_cubes)?;
        simulate_collateral_account_cube(&netted, config)
    })
}

fn net_trade_cubes<T: Real>(
    trade_cubes: &[NpvCube<T>],
) -> Result<NpvCube<T>, CollateralAllocationError> {
    if trade_cubes.is_empty() {
        return Err(CollateralAllocationError::InvalidAllocationInput(
            "at least one trade cube is required".into(),
        ));
    }
    validate_cube(&trade_cubes[0], "trade_cubes[0]")?;
    if trade_cubes[0].n_netting_sets != 1 {
        return Err(CollateralAllocationError::InvalidAllocationInput(
            "each per-trade cube must have n_netting_sets == 1".into(),
        ));
    }
    let times = &trade_cubes[0].times;
    let np = trade_cubes[0].n_paths;
    for (idx, tc) in trade_cubes.iter().enumerate().skip(1) {
        validate_cube(tc, &format!("trade_cubes[{idx}]"))?;
        if tc.n_netting_sets != 1 || tc.n_paths != np || tc.times != *times {
            return Err(CollateralAllocationError::InvalidAllocationInput(format!(
                "trade_cubes[{idx}] grid/path/slice shape mismatch with trade_cubes[0]"
            )));
        }
    }
    let mut netted = NpvCube::<T>::try_new(1, times.clone(), np)?;
    for tc in trade_cubes {
        for (dst, &src) in netted.data.iter_mut().zip(&tc.data) {
            *dst += src;
        }
    }
    Ok(netted)
}

// ---------------------------------------------------------------------------
// Netting-Set XVA Allocation (`exposureallocator.hpp` / `nettedexposurecalculator.cpp`)
// ---------------------------------------------------------------------------

/// Trade-level XVA allocation methodology for a legal netting set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XvaAllocationMethod {
    /// Pathwise Euler / Pykhtin-Rosen (2010) marginal allocation:
    /// $a_i = E_{\text{NS}} \cdot V_i / V_{\text{NS}}$ (with $V_i$ when $C = 0, u = 0$,
    /// and equal-share fallback $E_{\text{NS}} / M$ when $|V_{\text{NS}}| \le 10^{-12}$).
    MarginalPykhtinRosen,
    /// Directional relative fair-value allocation weighted by $\max(\pm V_i, 0) / \sum_j \max(\pm V_j, 0)$
    /// with equal-share fallback when the directional denominator vanishes.
    RelativeFairValueNet,
    /// Gross absolute fair-value allocation weighted by $|V_i| / \sum_j |V_j|$
    /// with equal-share fallback when $\sum_j |V_j|$ vanishes.
    RelativeFairValueGross,
    /// Leave-one-out incremental allocation $\mathrm{XVA}(\text{NS}) - \mathrm{XVA}(\text{NS} \setminus \{i\})$
    /// paired with standalone trade XVA diagnostics.
    IncrementalStandalone,
}

/// Allocated and standalone XVA metrics for a single trade within a netting set.
#[derive(Clone, Debug, PartialEq)]
pub struct TradeXvaAllocation<T: Real = f64> {
    pub trade_index: usize,
    pub allocated_epe: Vec<T>,
    pub allocated_ene: Vec<T>,
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub colva: T,
    pub total_xva: T,
    pub standalone_cva: T,
    pub standalone_dva: T,
    pub standalone_fca: T,
    pub standalone_fba: T,
}

/// Complete netting-set XVA valuation and per-trade allocation report.
#[derive(Clone, Debug, PartialEq)]
pub struct NettingSetXvaAllocationReport<T: Real = f64> {
    pub method: XvaAllocationMethod,
    pub netting_set_epe: Vec<T>,
    pub netting_set_ene: Vec<T>,
    pub netting_set_xva: BilateralXvaReport<T>,
    pub trade_allocations: Vec<TradeXvaAllocation<T>>,
}

struct StepXvaWeights<T: Real> {
    dt: f64,
    df: T,
    cva_mult: T,
    dva_mult: T,
    fca_mult: T,
    fba_mult: T,
    col_scale: T,
}

fn build_step_weights<T: Real>(
    times: &[f64],
    discount_factors: &[T],
    cpty_survival: &[T],
    own_survival: &[T],
    lgd_cpty: T,
    lgd_own: T,
    funding_spec: &BilateralFundingSpec<T>,
) -> Vec<StepXvaWeights<T>> {
    let nt = times.len();
    let mut out = Vec::with_capacity(nt);
    for k in 0..nt {
        let t = times[k];
        let prev = if k == 0 { 0.0 } else { times[k - 1] };
        let dt = t - prev;
        let df = discount_factors[k];
        let sc0 = if k == 0 {
            T::one()
        } else {
            cpty_survival[k - 1]
        };
        let sc = cpty_survival[k];
        let sb0 = if k == 0 {
            T::one()
        } else {
            own_survival[k - 1]
        };
        let sb = own_survival[k];
        let dt_t = T::from_f64(dt.max(0.0));
        let df_sc_sb_dt = df * sc * sb * dt_t;
        out.push(StepXvaWeights {
            dt,
            df,
            cva_mult: lgd_cpty * df * sb0 * (sc0 - sc),
            dva_mult: lgd_own * df * sc0 * (sb0 - sb),
            fca_mult: funding_spec.funding_borrow_spread * df_sc_sb_dt,
            fba_mult: funding_spec.funding_lend_spread * df_sc_sb_dt,
            col_scale: df_sc_sb_dt,
        });
    }
    out
}

/// Evaluates bilateral XVA and close-out adjustments $u_{\text{NS}, k}$ for a single netting-set
/// value array (and optional collateral cube), returning `(report, epe, ene, u_by_step)`.
fn evaluate_single_ns_xva<T: Real>(
    ns_values: &NpvCube<T>,
    collateral_cube: Option<&NpvCube<T>>,
    weights: &[StepXvaWeights<T>],
    funding_spec: &BilateralFundingSpec<T>,
) -> (BilateralXvaReport<T>, Vec<T>, Vec<T>, Vec<T>) {
    let nt = ns_values.times.len();
    let np = ns_values.n_paths;
    let inv_np = T::from_f64(1.0 / np as f64);

    let mut epe = vec![T::zero(); nt];
    let mut ene = vec![T::zero(); nt];
    let mut u_by_step = vec![T::zero(); nt];

    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fca = T::zero();
    let mut fba = T::zero();
    let mut colva = T::zero();
    let mut u_cont = T::zero();
    let mut iterations = 0usize;

    for k in (0..nt).rev() {
        let w = &weights[k];
        let v_slice = ns_values.time_slice(0, k);
        let c_slice = collateral_cube.map(|c| c.time_slice(0, k));

        let mut col_pos = T::zero();
        let mut col_neg = T::zero();
        if let Some(cs) = c_slice {
            for &c in cs {
                if c.val() > 0.0 {
                    col_pos += c;
                } else if c.val() < 0.0 {
                    col_neg -= c;
                }
            }
            col_pos *= inv_np;
            col_neg *= inv_np;
        }
        let co = if w.dt > 0.0 {
            (funding_spec.collateral_pay_spread * col_pos
                + funding_spec.collateral_rec_spread * col_neg)
                * w.col_scale
        } else {
            T::zero()
        };

        let max_iter = match funding_spec.close_out {
            XvaCloseOutConvention::RiskFree => 1,
            XvaCloseOutConvention::Replacement => 8,
        };
        let mut u_k = match funding_spec.close_out {
            XvaCloseOutConvention::RiskFree => T::zero(),
            XvaCloseOutConvention::Replacement => {
                if w.dt > 0.0 {
                    u_cont / w.df.max_val(T::from_f64(1e-12))
                } else {
                    T::zero()
                }
            }
        };

        let mut pos_avg = T::zero();
        let mut neg_avg = T::zero();
        let mut cv = T::zero();
        let mut dv = T::zero();
        let mut fc = T::zero();
        let mut fb = T::zero();

        for _ in 0..max_iter {
            let mut pos = T::zero();
            let mut neg = T::zero();
            for p in 0..np {
                let c = c_slice.map_or_else(T::zero, |cs| cs[p]);
                let e = v_slice[p] - u_k - c;
                if e.val() > 0.0 {
                    pos += e;
                } else if e.val() < 0.0 {
                    neg -= e;
                }
            }
            pos_avg = pos * inv_np;
            neg_avg = neg * inv_np;
            if w.dt > 0.0 {
                cv = w.cva_mult * pos_avg;
                dv = w.dva_mult * neg_avg;
                fc = w.fca_mult * pos_avg;
                fb = w.fba_mult * neg_avg;
            }
            if matches!(funding_spec.close_out, XvaCloseOutConvention::Replacement) && w.dt > 0.0 {
                let step_xva = cv - dv + fc - fb + co;
                let next_u = (u_cont + step_xva) / w.df.max_val(T::from_f64(1e-12));
                iterations += 1;
                let diff = (next_u - u_k).abs().val();
                u_k = next_u;
                if diff < 1e-12 {
                    break;
                }
            }
        }

        epe[k] = pos_avg;
        ene[k] = neg_avg;
        u_by_step[k] = u_k;
        if w.dt > 0.0 {
            u_cont += cv - dv + fc - fb + co;
            cva += cv;
            dva += dv;
            fca += fc;
            fba += fb;
            colva += co;
        }
    }

    let report = BilateralXvaReport {
        cva,
        dva,
        fca,
        fba,
        colva,
        total_xva: cva - dva + fca - fba + colva,
        fixed_point_iterations: iterations,
    };
    (report, epe, ene, u_by_step)
}

/// Computes netting-set [`BilateralXvaReport`] and allocates EPE, ENE, CVA, DVA, FCA, FBA,
/// and COLVA across the individual trades in `trade_cubes`.
///
/// For [`XvaAllocationMethod::MarginalPykhtinRosen`], [`XvaAllocationMethod::RelativeFairValueNet`],
/// and [`XvaAllocationMethod::RelativeFairValueGross`], exact pathwise additive conservation
/// $\sum_i \mathrm{CVA}_i = \mathrm{CVA}_{\text{NS}}$, $\sum_i \mathrm{DVA}_i = \mathrm{DVA}_{\text{NS}}$,
/// $\sum_i \mathrm{FCA}_i = \mathrm{FCA}_{\text{NS}}$, $\sum_i \mathrm{FBA}_i = \mathrm{FBA}_{\text{NS}}$
/// holds identically (including when $V_{\text{NS}}(t, \omega) = 0$ with $C(t, \omega) \neq 0$,
/// resolved by an equal-share $1/M$ fallback).
#[allow(clippy::too_many_arguments)]
pub fn try_allocate_netting_set_xva<T: Real>(
    trade_cubes: &[NpvCube<T>],
    collateral_cube: Option<&NpvCube<T>>,
    discount_factors: &[T],
    cpty_survival: &[T],
    own_survival: &[T],
    cpty_recovery: T,
    own_recovery: T,
    funding_spec: &BilateralFundingSpec<T>,
    method: XvaAllocationMethod,
) -> Result<NettingSetXvaAllocationReport<T>, CollateralAllocationError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let netted = net_trade_cubes(trade_cubes)?;
        let nt = netted.times.len();
        let np = netted.n_paths;
        let m_trades = trade_cubes.len();

        if let Some(cc) = collateral_cube {
            validate_cube(cc, "collateral_cube")?;
            if cc.n_netting_sets != 1 || cc.n_paths != np || cc.times != netted.times {
                return Err(CollateralAllocationError::InvalidAllocationInput(
                    "collateral_cube shape or time grid does not match trade_cubes".into(),
                ));
            }
        }
        if discount_factors.len() != nt || cpty_survival.len() != nt || own_survival.len() != nt {
            return Err(CollateralAllocationError::InvalidAllocationInput(
                "discount_factors, cpty_survival, and own_survival must match cube.times.len()"
                    .into(),
            ));
        }
        if discount_factors
            .iter()
            .any(|d| !d.all_lanes_finite() || d.val() <= 0.0)
        {
            return Err(CollateralAllocationError::InvalidAllocationInput(
                "discount_factors must be finite and strictly positive".into(),
            ));
        }
        for (slice, name) in [
            (cpty_survival, "cpty_survival"),
            (own_survival, "own_survival"),
        ] {
            if slice
                .iter()
                .any(|s| !s.all_lanes_finite() || s.val() < 0.0 || s.val() > 1.0)
            {
                return Err(CollateralAllocationError::InvalidAllocationInput(format!(
                    "{name} must be finite and lie in [0, 1]"
                )));
            }
            if slice.windows(2).any(|w| w[1].val() > w[0].val() + 1e-12) {
                return Err(CollateralAllocationError::InvalidAllocationInput(format!(
                    "{name} must be non-increasing over time"
                )));
            }
        }
        for (name, val) in [
            ("cpty_recovery", cpty_recovery),
            ("own_recovery", own_recovery),
            ("lgd_counterparty", funding_spec.lgd_counterparty),
            ("lgd_own", funding_spec.lgd_own),
            ("funding_borrow_spread", funding_spec.funding_borrow_spread),
            ("funding_lend_spread", funding_spec.funding_lend_spread),
            ("collateral_pay_spread", funding_spec.collateral_pay_spread),
            ("collateral_rec_spread", funding_spec.collateral_rec_spread),
        ] {
            if !val.all_lanes_finite() {
                return Err(CollateralAllocationError::NonFiniteValue(name.into()));
            }
        }
        if !(0.0..=1.0).contains(&cpty_recovery.val())
            || !(0.0..=1.0).contains(&own_recovery.val())
            || !(0.0..=1.0).contains(&funding_spec.lgd_counterparty.val())
            || !(0.0..=1.0).contains(&funding_spec.lgd_own.val())
        {
            return Err(CollateralAllocationError::InvalidAllocationInput(
                "recoveries and LGDs must lie in [0, 1]".into(),
            ));
        }
        if (1.0 - cpty_recovery.val() - funding_spec.lgd_counterparty.val()).abs() > 1e-12
            || (1.0 - own_recovery.val() - funding_spec.lgd_own.val()).abs() > 1e-12
        {
            return Err(CollateralAllocationError::InvalidAllocationInput(
                "recoveries must match 1 - BilateralFundingSpec LGDs".into(),
            ));
        }

        let lgd_cpty = if funding_spec.lgd_counterparty.has_nonzero_derivative_lanes() {
            funding_spec.lgd_counterparty
        } else {
            T::one() - cpty_recovery
        };
        let lgd_own = if funding_spec.lgd_own.has_nonzero_derivative_lanes() {
            funding_spec.lgd_own
        } else {
            T::one() - own_recovery
        };

        let weights = build_step_weights(
            &netted.times,
            discount_factors,
            cpty_survival,
            own_survival,
            lgd_cpty,
            lgd_own,
            funding_spec,
        );

        let (ns_report, ns_epe, ns_ene, u_by_step) =
            evaluate_single_ns_xva(&netted, collateral_cube, &weights, funding_spec);

        // Standalone XVA per trade (uncollateralized standalone benchmark).
        let mut standalone_reports = Vec::with_capacity(m_trades);
        for tc in trade_cubes {
            let (st_rep, _, _, _) = evaluate_single_ns_xva(tc, None, &weights, funding_spec);
            standalone_reports.push(st_rep);
        }

        let inv_np = T::from_f64(1.0 / np as f64);
        let inv_m = T::from_f64(1.0 / m_trades as f64);
        let zero_tol = 1e-12_f64;

        let mut alloc_epe = vec![vec![T::zero(); nt]; m_trades];
        let mut alloc_ene = vec![vec![T::zero(); nt]; m_trades];
        let mut alloc_cva = vec![T::zero(); m_trades];
        let mut alloc_dva = vec![T::zero(); m_trades];
        let mut alloc_fca = vec![T::zero(); m_trades];
        let mut alloc_fba = vec![T::zero(); m_trades];
        let mut alloc_colva = vec![T::zero(); m_trades];

        match method {
            XvaAllocationMethod::IncrementalStandalone => {
                if m_trades == 1 {
                    alloc_epe[0] = ns_epe.clone();
                    alloc_ene[0] = ns_ene.clone();
                    alloc_cva[0] = ns_report.cva;
                    alloc_dva[0] = ns_report.dva;
                    alloc_fca[0] = ns_report.fca;
                    alloc_fba[0] = ns_report.fba;
                    alloc_colva[0] = ns_report.colva;
                } else {
                    let mut loo_cube = NpvCube::<T>::try_new(1, netted.times.clone(), np)?;
                    for i in 0..m_trades {
                        let ti_data = &trade_cubes[i].data;
                        for (dst, (&ns_v, &tr_v)) in loo_cube
                            .data
                            .iter_mut()
                            .zip(netted.data.iter().zip(ti_data))
                        {
                            *dst = ns_v - tr_v;
                        }
                        let (loo_rep, loo_epe, loo_ene, _) = evaluate_single_ns_xva(
                            &loo_cube,
                            collateral_cube,
                            &weights,
                            funding_spec,
                        );
                        for k in 0..nt {
                            alloc_epe[i][k] = ns_epe[k] - loo_epe[k];
                            alloc_ene[i][k] = ns_ene[k] - loo_ene[k];
                        }
                        alloc_cva[i] = ns_report.cva - loo_rep.cva;
                        alloc_dva[i] = ns_report.dva - loo_rep.dva;
                        alloc_fca[i] = ns_report.fca - loo_rep.fca;
                        alloc_fba[i] = ns_report.fba - loo_rep.fba;
                        alloc_colva[i] = ns_report.colva - loo_rep.colva;
                    }
                }
            }
            XvaAllocationMethod::MarginalPykhtinRosen
            | XvaAllocationMethod::RelativeFairValueNet
            | XvaAllocationMethod::RelativeFairValueGross => {
                let mut v_i_buf = vec![T::zero(); m_trades];
                for k in 0..nt {
                    let w = &weights[k];
                    let v_ns_slice = netted.time_slice(0, k);
                    let c_slice = collateral_cube.map(|c| c.time_slice(0, k));
                    let u_k = u_by_step[k];

                    for p in 0..np {
                        for i in 0..m_trades {
                            v_i_buf[i] = trade_cubes[i].time_slice(0, k)[p];
                        }
                        let v_ns = v_ns_slice[p];
                        let c = c_slice.map_or_else(T::zero, |cs| cs[p]);
                        let e_ns = v_ns - u_k - c;
                        let e_pos = if e_ns.val() > 0.0 { e_ns } else { T::zero() };
                        let e_neg = if e_ns.val() < 0.0 { -e_ns } else { T::zero() };

                        match method {
                            XvaAllocationMethod::MarginalPykhtinRosen => {
                                let no_shift = c.val() == 0.0
                                    && !c.has_nonzero_derivative_lanes()
                                    && u_k.val() == 0.0
                                    && !u_k.has_nonzero_derivative_lanes();
                                if e_ns.val() > 0.0 {
                                    if no_shift {
                                        for i in 0..m_trades {
                                            alloc_epe[i][k] += v_i_buf[i];
                                        }
                                    } else if v_ns.val().abs() <= zero_tol {
                                        let share = e_pos * inv_m;
                                        for row in &mut alloc_epe {
                                            row[k] += share;
                                        }
                                    } else {
                                        let ratio = e_pos / v_ns;
                                        for i in 0..m_trades {
                                            alloc_epe[i][k] += ratio * v_i_buf[i];
                                        }
                                    }
                                } else if e_ns.val() < 0.0 {
                                    if no_shift {
                                        for i in 0..m_trades {
                                            alloc_ene[i][k] -= v_i_buf[i];
                                        }
                                    } else if v_ns.val().abs() <= zero_tol {
                                        let share = e_neg * inv_m;
                                        for row in &mut alloc_ene {
                                            row[k] += share;
                                        }
                                    } else {
                                        let ratio = e_neg / v_ns;
                                        for i in 0..m_trades {
                                            alloc_ene[i][k] += ratio * v_i_buf[i];
                                        }
                                    }
                                }
                            }
                            XvaAllocationMethod::RelativeFairValueNet => {
                                if e_ns.val() > 0.0 {
                                    let mut pos_sum = T::zero();
                                    for &vi in &v_i_buf {
                                        if vi.val() > 0.0 {
                                            pos_sum += vi;
                                        }
                                    }
                                    if pos_sum.val() > zero_tol {
                                        let scale = e_pos / pos_sum;
                                        for i in 0..m_trades {
                                            if v_i_buf[i].val() > 0.0 {
                                                alloc_epe[i][k] += scale * v_i_buf[i];
                                            }
                                        }
                                    } else {
                                        let share = e_pos * inv_m;
                                        for row in &mut alloc_epe {
                                            row[k] += share;
                                        }
                                    }
                                } else if e_ns.val() < 0.0 {
                                    let mut neg_sum = T::zero();
                                    for &vi in &v_i_buf {
                                        if vi.val() < 0.0 {
                                            neg_sum -= vi;
                                        }
                                    }
                                    if neg_sum.val() > zero_tol {
                                        let scale = e_neg / neg_sum;
                                        for i in 0..m_trades {
                                            if v_i_buf[i].val() < 0.0 {
                                                alloc_ene[i][k] -= scale * v_i_buf[i];
                                            }
                                        }
                                    } else {
                                        let share = e_neg * inv_m;
                                        for row in &mut alloc_ene {
                                            row[k] += share;
                                        }
                                    }
                                }
                            }
                            XvaAllocationMethod::RelativeFairValueGross => {
                                if e_ns.val() != 0.0 {
                                    let mut gross_sum = T::zero();
                                    for &vi in &v_i_buf {
                                        gross_sum += abs_ad(vi);
                                    }
                                    if gross_sum.val() > zero_tol {
                                        if e_ns.val() > 0.0 {
                                            let scale = e_pos / gross_sum;
                                            for i in 0..m_trades {
                                                alloc_epe[i][k] += scale * abs_ad(v_i_buf[i]);
                                            }
                                        } else {
                                            let scale = e_neg / gross_sum;
                                            for i in 0..m_trades {
                                                alloc_ene[i][k] += scale * abs_ad(v_i_buf[i]);
                                            }
                                        }
                                    } else if e_ns.val() > 0.0 {
                                        let share = e_pos * inv_m;
                                        for row in &mut alloc_epe {
                                            row[k] += share;
                                        }
                                    } else {
                                        let share = e_neg * inv_m;
                                        for row in &mut alloc_ene {
                                            row[k] += share;
                                        }
                                    }
                                }
                            }
                            XvaAllocationMethod::IncrementalStandalone => unreachable!(),
                        }

                        // Allocate pathwise COLVA contribution using exact additive weights.
                        if w.dt > 0.0 && c.val() != 0.0 {
                            let col_cost = if c.val() > 0.0 {
                                funding_spec.collateral_pay_spread * c
                            } else {
                                funding_spec.collateral_rec_spread * (-c)
                            } * w.col_scale
                                * inv_np;
                            let mut gross_sum = T::zero();
                            for &vi in &v_i_buf {
                                gross_sum += abs_ad(vi);
                            }
                            if gross_sum.val() > zero_tol {
                                let scale = col_cost / gross_sum;
                                for i in 0..m_trades {
                                    alloc_colva[i] += scale * abs_ad(v_i_buf[i]);
                                }
                            } else {
                                let share = col_cost * inv_m;
                                for slot in &mut alloc_colva {
                                    *slot += share;
                                }
                            }
                        }
                    }

                    for i in 0..m_trades {
                        alloc_epe[i][k] *= inv_np;
                        alloc_ene[i][k] *= inv_np;
                        if w.dt > 0.0 {
                            alloc_cva[i] += w.cva_mult * alloc_epe[i][k];
                            alloc_dva[i] += w.dva_mult * alloc_ene[i][k];
                            alloc_fca[i] += w.fca_mult * alloc_epe[i][k];
                            alloc_fba[i] += w.fba_mult * alloc_ene[i][k];
                        }
                    }
                }
            }
        }

        let mut trade_allocations = Vec::with_capacity(m_trades);
        for i in 0..m_trades {
            let total_xva =
                alloc_cva[i] - alloc_dva[i] + alloc_fca[i] - alloc_fba[i] + alloc_colva[i];
            if !total_xva.all_lanes_finite() {
                return Err(CollateralAllocationError::NonFiniteValue(format!(
                    "allocated total XVA for trade {i}"
                )));
            }
            trade_allocations.push(TradeXvaAllocation {
                trade_index: i,
                allocated_epe: std::mem::take(&mut alloc_epe[i]),
                allocated_ene: std::mem::take(&mut alloc_ene[i]),
                cva: alloc_cva[i],
                dva: alloc_dva[i],
                fca: alloc_fca[i],
                fba: alloc_fba[i],
                colva: alloc_colva[i],
                total_xva,
                standalone_cva: standalone_reports[i].cva,
                standalone_dva: standalone_reports[i].dva,
                standalone_fca: standalone_reports[i].fca,
                standalone_fba: standalone_reports[i].fba,
            });
        }

        Ok(NettingSetXvaAllocationReport {
            method,
            netting_set_epe: ns_epe,
            netting_set_ene: ns_ene,
            netting_set_xva: ns_report,
            trade_allocations,
        })
    })
}
