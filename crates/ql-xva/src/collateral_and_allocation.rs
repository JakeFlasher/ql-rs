//! Pathwise CSA collateral account ledger (`orea/aggregation/collateralaccount.hpp`)
//! and netting-set XVA allocation engine (`orea/aggregation/exposureallocator.hpp`
//! and `nettedexposurecalculator.cpp`).

use crate::cube::{CubeError, NpvCube, valid_exposure_times};
use crate::metrics::{
    BilateralFundingSpec, BilateralXvaReport, ExposureSum, StepXvaWeights, sum_three,
    valid_survival_curve,
};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::sample_moments::OrderedSum;
use std::collections::VecDeque;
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
    if !valid_exposure_times(&cube.times) {
        return Err(CollateralAllocationError::Cube(CubeError::InvalidTimeGrid));
    }
    let expected = NpvCube::<T>::data_len(cube.n_netting_sets, cube.times.len(), cube.n_paths)
        .ok_or(CubeError::DimensionOverflow)?;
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

// A small threshold or a new target can be lost when a much larger
// balance is offset. Carry the rounding remainder through settlement.
#[derive(Clone, Copy)]
struct Cash<T> {
    amount: T,
    remainder: T,
}

impl<T: Real> Cash<T> {
    fn new(amount: T) -> Self {
        Self {
            amount,
            remainder: T::zero(),
        }
    }

    fn sum(parts: impl IntoIterator<Item = T>) -> Result<Self, CollateralAllocationError> {
        let mut sum = OrderedSum::default();
        for part in parts {
            if part.val() != 0. || part.has_nonzero_derivative_lanes() {
                sum.add(part);
            }
        }
        let (amount, remainder) = sum.split_value();
        if !amount.all_lanes_finite() || !remainder.all_lanes_finite() {
            return Err(CollateralAllocationError::NonFiniteValue(
                "margin balance or transfer".into(),
            ));
        }
        Ok(Self { amount, remainder })
    }

    fn value(self) -> T {
        self.amount + self.remainder
    }

    fn accrued(self, rate: T, dt: f64) -> Result<Self, CollateralAllocationError> {
        if (rate.val() * dt).abs() < 1e-8 {
            let interest = (rate * dt).exp_m1();
            return Self::sum([
                self.amount,
                self.remainder,
                self.amount * interest,
                self.remainder * interest,
            ]);
        }
        Self::sum([
            accrue(self.amount, rate, dt),
            accrue(self.remainder, rate, dt),
        ])
    }
}

/// Computes target Credit Support Amount (ORE `CollateralExposureHelper::creditSupportAmount`).
fn credit_support_amount<T: Real>(
    mtm: T,
    cfg: &CollateralAccountConfig<T>,
) -> Result<Cash<T>, CollateralAllocationError> {
    let call = mtm.val() + cfg.independent_amount.val() >= 0.0;
    let threshold = if call {
        -cfg.threshold_call
    } else {
        cfg.threshold_post
    };
    let excess = Cash::sum([mtm, cfg.independent_amount, threshold])?;
    let v = excess.value().val();
    if (call && v > 0.0) || (!call && v < 0.0) {
        Ok(excess)
    } else {
        Ok(Cash::new(T::zero()))
    }
}

fn accrue<T: Real>(balance: T, rate: T, dt: f64) -> T {
    if balance.val() == 0.0 && !balance.has_nonzero_derivative_lanes() {
        return balance;
    }
    let log = rate.val() * dt;
    if log.abs() < 700.0 {
        return balance * (rate * T::from_f64(dt)).exp();
    }
    // The growth factor can overflow or underflow while the balance and
    // its rate sensitivities remain representable.
    let mut factor = ScaledJetCoeff::from_log_product(1.0, log);
    let h = rate - rate.val();
    let mut terms = vec![(factor, vec![balance])];
    for i in 1..=T::derivative_order() {
        factor = factor * dt / i as f64;
        let mut powers = vec![h; i + 1];
        powers[0] = balance;
        terms.push((factor, powers));
    }
    T::sum_product_terms(&terms)
}

// A regular grid can round i * dt or i / basis differently from
// request + lag. Recognize an exact tick using only the observed prefix.
// The first possible payment index is the lag in grid ticks.
fn regular_payments(times: &[f64], lag: f64) -> std::ops::Range<usize> {
    let origin = usize::from(times[0] == 0.);
    if lag == 0. || origin == times.len() {
        return 0..0;
    }
    let step = times[origin];
    let delay = (lag / step).round();
    let basis = step.recip().round();
    let mut multiple = delay * step == lag;
    let mut fraction = 1. / basis == step && delay / basis == lag;
    let mut payments = delay as usize..times.len();
    for (k, &t) in times.iter().enumerate().skip(origin) {
        let tick = (k + 1 - origin) as f64;
        multiple &= tick * step == t;
        fraction &= tick / basis == t;
        if !multiple && !fraction {
            payments.end = k;
            break;
        }
    }
    payments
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

        let mut pending = VecDeque::<(MarginCall<T>, T)>::new();
        let lag = config.settlement_lag_years;
        let regular = regular_payments(&cube.times, lag);

        for ns in 0..n_ns {
            let mut profiles = vec![[ExposureSum::new(); 3]; nt];
            for p in 0..np {
                let mut balance = Cash::new(config.initial_balance);
                let mut cur_t = 0.0_f64;
                pending.clear();

                for (k, &t_k) in cube.times.iter().enumerate() {
                    let on_tick = |mc: &MarginCall<T>| {
                        regular.contains(&k) && cube.times[k - regular.start] == mc.request_time
                    };
                    while let Some((mc, tail)) =
                        pending.pop_front_if(|(mc, _)| mc.pay_time <= t_k || on_tick(mc))
                    {
                        let pay_t = if on_tick(&mc) {
                            t_k
                        } else {
                            mc.pay_time.max(cur_t)
                        };
                        if apply_accrual && pay_t > cur_t {
                            balance = balance.accrued(config.accrual_rate, pay_t - cur_t)?;
                        }
                        balance = Cash::sum([balance.amount, mc.amount, balance.remainder, tail])?;
                        cur_t = pay_t;
                    }

                    // 2. Accrue settled balance up to t_k.
                    if apply_accrual && t_k > cur_t {
                        balance = balance.accrued(config.accrual_rate, t_k - cur_t)?;
                    }
                    cur_t = t_k;

                    // 3. Evaluate new margin call on eligible call steps.
                    let v = cube.time_slice(ns, k)[p];
                    if k % config.margin_call_step_stride == 0 {
                        let target = credit_support_amount(v, config)?;
                        let open =
                            Cash::sum(pending.iter().flat_map(|(mc, tail)| [mc.amount, *tail]))?;
                        let transfer = Cash::sum([
                            target.amount,
                            -balance.amount,
                            -open.amount,
                            target.remainder,
                            -balance.remainder,
                            -open.remainder,
                        ])?;
                        let shortfall = transfer.value();
                        if !shortfall.all_lanes_finite() {
                            return Err(CollateralAllocationError::NonFiniteValue(
                                "margin transfer".into(),
                            ));
                        }
                        let mta = if shortfall.val() >= 0.0 {
                            config.mta_call
                        } else {
                            config.mta_post
                        };
                        let abs_sf = shortfall.val().abs();
                        let triggers = abs_sf >= mta.val()
                            && (abs_sf > 0.0
                                || (mta.val() == 0.0 && shortfall.has_nonzero_derivative_lanes()));
                        if triggers {
                            let delayed = lag > 0.
                                && match config.lag_mode {
                                    CollateralLagMode::NoLag => false,
                                    CollateralLagMode::Symmetric => true,
                                    CollateralLagMode::AsymmetricCva => shortfall.val() > 0.,
                                    CollateralLagMode::AsymmetricDva => shortfall.val() < 0.,
                                };
                            if !delayed {
                                balance = Cash::sum([
                                    target.amount,
                                    -open.amount,
                                    target.remainder,
                                    -open.remainder,
                                ])?;
                            } else {
                                let pay_time = t_k + lag;
                                if !pay_time.is_finite() {
                                    return Err(CollateralAllocationError::NonFiniteValue(
                                        "margin settlement time".into(),
                                    ));
                                }
                                // All delayed calls share one lag, hence FIFO.
                                pending.push_back((
                                    MarginCall {
                                        amount: transfer.amount,
                                        request_time: t_k,
                                        pay_time,
                                    },
                                    transfer.remainder,
                                ));
                            }
                        }
                    }

                    // 4. Record settled collateral balance and collateralized exposure.
                    let exp = sum_three(v, -balance.amount, -balance.remainder);
                    let settled = balance.value();
                    collateral_cube.set(ns, k, p, settled);
                    exposure_cube.set(ns, k, p, exp);
                    profiles[k][0].push(settled);
                    profiles[k][1].push(if exp.val() > 0.0 { exp } else { T::zero() });
                    profiles[k][2].push(if exp.val() < 0.0 { -exp } else { T::zero() });
                }
            }

            for (k, sums) in profiles.into_iter().enumerate() {
                let means = sums.map(|sum| sum.per_path(inv_np, T::one()));
                if !means.iter().all(Real::all_lanes_finite) {
                    return Err(CollateralAllocationError::NonFiniteValue(
                        "collateral profile".into(),
                    ));
                }
                [
                    expected_collateral[ns][k],
                    expected_epe[ns][k],
                    expected_ene[ns][k],
                ] = means;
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
        let netted = net_trade_cubes(trade_cubes, None)?;
        simulate_collateral_account_cube(&netted, config)
    })
}

fn net_trade_cubes<T: Real>(
    trade_cubes: &[NpvCube<T>],
    mut totals: Option<&mut Vec<OrderedSum<T>>>,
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
    if let Some(totals) = &mut totals {
        totals.reserve(netted.data.len());
    }
    for (i, dst) in netted.data.iter_mut().enumerate() {
        let mut net = OrderedSum::default();
        for trade in trade_cubes {
            net.add(trade.data[i]);
        }
        if let Some(totals) = &mut totals {
            totals.push(net);
        }
        *dst = net.value();
        if !dst.all_lanes_finite() {
            return Err(CollateralAllocationError::NonFiniteValue(
                "netted trade value".into(),
            ));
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

fn evaluate_single_ns_xva<T: Real>(
    ns_values: &NpvCube<T>,
    collateral_cube: Option<&NpvCube<T>>,
    weights: &[StepXvaWeights<T>],
    spec: &BilateralFundingSpec<T>,
    mut record: impl FnMut(usize, T, T, T),
) -> Result<BilateralXvaReport<T>, CollateralAllocationError> {
    let inv_np = T::from_f64(1.0 / ns_values.n_paths as f64);
    let mean = |sum: ExposureSum<T>| sum.per_path(inv_np, T::one());
    let mut report = BilateralXvaReport::zero();
    let mut continuation = T::zero();
    let mut residuals = vec![
        T::zero();
        if collateral_cube.is_some() {
            ns_values.n_paths
        } else {
            0
        }
    ];
    for (k, w) in weights.iter().enumerate().rev() {
        let values = ns_values.time_slice(0, k);
        let mut col_pos = ExposureSum::new();
        let mut col_neg = ExposureSum::new();
        let paths = if let Some(cc) = collateral_cube {
            for ((e, &v), &c) in residuals.iter_mut().zip(values).zip(cc.time_slice(0, k)) {
                *e = v - c;
                if c.val() > 0.0 {
                    col_pos.push(c);
                } else if c.val() < 0.0 {
                    col_neg.push(-c);
                }
            }
            &residuals[..]
        } else {
            values
        };
        let co = (spec.collateral_pay_spread * col_pos.per_path_with_zeros(inv_np)
            + spec.collateral_rec_spread * col_neg.per_path_with_zeros(inv_np))
            * w.col_scale;
        let step = w.solve(paths, continuation, co, spec.close_out, mean, false);
        if !step.report.finite()
            || ![step.epe, step.ene, step.shift]
                .iter()
                .all(Real::all_lanes_finite)
        {
            return Err(CollateralAllocationError::NonFiniteValue(
                "netting set close-out".into(),
            ));
        }
        if !step.converged {
            return Err(CollateralAllocationError::InvalidAllocationInput(
                "replacement close-out failed to converge".into(),
            ));
        }
        record(k, step.epe, step.ene, step.shift);
        continuation += step.report.total_xva;
        report.accumulate(&step.report);
    }
    let report = report.finish();
    if !report.finite() {
        return Err(CollateralAllocationError::NonFiniteValue(
            "netting set XVA".into(),
        ));
    }
    Ok(report)
}

/// Split one signed path contribution, retaining the equal-share rule for
/// negligible denominators and the ordinary path order for normal amounts.
fn allocate_weighted<T: Real>(
    values: &[T],
    amount: T,
    net: Option<T>,
    inv_m: T,
    weight: impl Fn(T) -> T,
    mut assign: impl FnMut(usize, T),
) {
    let mut denominator =
        net.unwrap_or_else(|| values.iter().fold(T::zero(), |sum, &v| sum + weight(v)));
    let mut numerator = amount;
    if !denominator.all_lanes_finite() && net.is_none() {
        let mut sum = ExposureSum::new();
        for &v in values {
            sum.push(weight(v));
        }
        denominator = sum.mean();
        numerator *= inv_m;
    }
    if denominator.val().abs() <= 1e-12 {
        let share = amount * inv_m;
        for i in 0..values.len() {
            assign(i, share);
        }
        return;
    }
    let ratio = numerator / denominator;
    let scaled = !ratio.all_lanes_finite()
        || (numerator.val() != 0.0 && ratio.val().abs() < f64::MIN_POSITIVE);
    for (i, &v) in values.iter().enumerate() {
        let w = weight(v);
        let share = if scaled {
            ql_math::scaled_math::mul_ratio(w, numerator, denominator)
        } else {
            ratio * w
        };
        assign(i, share);
    }
}

/// Computes netting-set [`BilateralXvaReport`] and allocates EPE, ENE, CVA, DVA, FCA, FBA,
/// and COLVA across the individual trades in `trade_cubes`.
/// Both survival curves start at one at time zero and must be nonincreasing.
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
        let mut totals = Vec::new();
        let leave_one_out =
            method == XvaAllocationMethod::IncrementalStandalone && trade_cubes.len() > 1;
        let netted = net_trade_cubes(trade_cubes, leave_one_out.then_some(&mut totals))?;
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
        if discount_factors.len() != nt
            || discount_factors
                .iter()
                .any(|d| !d.all_lanes_finite() || d.val() <= 0.0)
        {
            return Err(CollateralAllocationError::InvalidAllocationInput(
                "discount_factors must match the grid and be finite and strictly positive".into(),
            ));
        }
        for (slice, name) in [
            (cpty_survival, "cpty_survival"),
            (own_survival, "own_survival"),
        ] {
            if !valid_survival_curve(&netted.times, slice) {
                return Err(CollateralAllocationError::InvalidAllocationInput(format!(
                    "{name} must match the grid and be finite, nonnegative and nonincreasing from one at time zero"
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

        let spec = BilateralFundingSpec {
            lgd_counterparty: lgd_cpty,
            lgd_own,
            ..*funding_spec
        };
        let weights: Vec<_> = (0..nt)
            .map(|k| {
                StepXvaWeights::new(
                    &netted.times,
                    k,
                    discount_factors[k],
                    cpty_survival,
                    own_survival,
                    &spec,
                )
            })
            .collect();
        let mut ns_epe = vec![T::zero(); nt];
        let mut ns_ene = vec![T::zero(); nt];
        let mut u_by_step = vec![T::zero(); nt];
        let ns_report = evaluate_single_ns_xva(
            &netted,
            collateral_cube,
            &weights,
            funding_spec,
            |k, epe, ene, shift| {
                ns_epe[k] = epe;
                ns_ene[k] = ene;
                u_by_step[k] = shift;
            },
        )?;

        let inv_np = T::from_f64(1.0 / np as f64);
        let inv_m = T::from_f64(1.0 / m_trades as f64);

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
                        // Keep the low part until the removed trade cancels.
                        for ((dst, &net), &tr_v) in
                            loo_cube.data.iter_mut().zip(&totals).zip(ti_data)
                        {
                            let mut remaining = net;
                            remaining.add(-tr_v);
                            *dst = remaining.value();
                        }
                        let loo_rep = evaluate_single_ns_xva(
                            &loo_cube,
                            collateral_cube,
                            &weights,
                            funding_spec,
                            |k, epe, ene, _| {
                                alloc_epe[i][k] = ns_epe[k] - epe;
                                alloc_ene[i][k] = ns_ene[k] - ene;
                            },
                        )?;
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
                let mut values = vec![T::zero(); m_trades];
                let mut positive = vec![ExposureSum::new(); m_trades];
                let mut negative = vec![ExposureSum::new(); m_trades];
                for (k, w) in weights.iter().enumerate() {
                    let v_ns_slice = netted.time_slice(0, k);
                    let c_slice = collateral_cube.map(|c| c.time_slice(0, k));
                    let u = u_by_step[k];
                    positive.fill(ExposureSum::new());
                    negative.fill(ExposureSum::new());
                    for (p, &net) in v_ns_slice.iter().enumerate() {
                        let c = c_slice.map_or_else(T::zero, |cs| cs[p]);
                        let exposure = (net - c) - u;
                        let allocate_colva = w.dt > 0.0 && c.val() != 0.0;
                        if exposure.val() == 0.0 && !allocate_colva {
                            continue;
                        }
                        for (value, trade) in values.iter_mut().zip(trade_cubes) {
                            *value = trade.time_slice(0, k)[p];
                        }

                        if exposure.val() != 0.0 {
                            let long = exposure.val() > 0.0;
                            let sums = if long { &mut positive } else { &mut negative };
                            let magnitude = abs_ad(exposure);
                            let mut assign = |i: usize, share| sums[i].push(share);
                            match method {
                                XvaAllocationMethod::MarginalPykhtinRosen => {
                                    let unshifted = c.val() == 0.0
                                        && !c.has_nonzero_derivative_lanes()
                                        && u.val() == 0.0
                                        && !u.has_nonzero_derivative_lanes();
                                    if unshifted {
                                        for (i, &v) in values.iter().enumerate() {
                                            assign(i, if long { v } else { -v });
                                        }
                                    } else {
                                        allocate_weighted(
                                            &values,
                                            magnitude,
                                            Some(net),
                                            inv_m,
                                            |v| v,
                                            assign,
                                        );
                                    }
                                }
                                XvaAllocationMethod::RelativeFairValueNet => {
                                    let directional = |v: T| {
                                        let v = if long { v } else { -v };
                                        if v.val() > 0.0 { v } else { T::zero() }
                                    };
                                    allocate_weighted(
                                        &values,
                                        magnitude,
                                        None,
                                        inv_m,
                                        directional,
                                        assign,
                                    );
                                }
                                XvaAllocationMethod::RelativeFairValueGross => {
                                    allocate_weighted(
                                        &values, magnitude, None, inv_m, abs_ad, assign,
                                    );
                                }
                                XvaAllocationMethod::IncrementalStandalone => unreachable!(),
                            }
                        }
                        if allocate_colva {
                            let cost = if c.val() > 0.0 {
                                funding_spec.collateral_pay_spread * c
                            } else {
                                funding_spec.collateral_rec_spread * (-c)
                            } * w.col_scale
                                * inv_np;
                            allocate_weighted(&values, cost, None, inv_m, abs_ad, |i, share| {
                                alloc_colva[i] += share;
                            });
                        }
                    }

                    for i in 0..m_trades {
                        alloc_epe[i][k] = positive[i].per_path_with_zeros(inv_np);
                        alloc_ene[i][k] = negative[i].per_path_with_zeros(inv_np);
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
            if !total_xva.all_lanes_finite()
                || alloc_epe[i]
                    .iter()
                    .chain(&alloc_ene[i])
                    .any(|x| !x.all_lanes_finite())
            {
                return Err(CollateralAllocationError::NonFiniteValue(format!(
                    "allocated XVA or exposure for trade {i}"
                )));
            }
            let standalone = if m_trades == 1 && collateral_cube.is_none() {
                ns_report
            } else {
                evaluate_single_ns_xva(
                    &trade_cubes[i],
                    None,
                    &weights,
                    funding_spec,
                    |_, _, _, _| {},
                )?
            };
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
                standalone_cva: standalone.cva,
                standalone_dva: standalone.dva,
                standalone_fca: standalone.fca,
                standalone_fba: standalone.fba,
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
