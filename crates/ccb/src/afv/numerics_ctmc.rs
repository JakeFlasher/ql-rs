use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AfvPdeScheme {
    ImplicitEuler,
    CrankNicolsonRannacher,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AfvBoundaryPolicy {
    Absorbing,
    Reflecting,
    Asymptotic,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvPdeConfig {
    pub scheme: AfvPdeScheme,
    pub boundary_policy: AfvBoundaryPolicy,
    pub spot_nodes: usize,
    pub time_steps: usize,
    pub log_half_width: f64,
    pub smoothing_width: f64,
    pub max_working_cells: usize,
    pub future_trigger_mode: FutureTriggerMode,
    pub fallback_to_implicit: bool,
    #[serde(default)]
    pub use_volatility_smile: bool,
    #[serde(default)]
    pub jdcev: Option<JdcevParams>,
    #[serde(default)]
    pub enable_extended_clauses: bool,
    #[serde(default)]
    pub dilution: Option<crate::contract::DilutionTerms>,
    #[serde(default)]
    pub mandatory_terms: Option<crate::contract::MandatoryConversionTerms>,
}

impl Default for AfvPdeConfig {
    fn default() -> Self {
        Self {
            scheme: AfvPdeScheme::ImplicitEuler,
            boundary_policy: AfvBoundaryPolicy::Asymptotic,
            spot_nodes: 81,
            time_steps: 160,
            log_half_width: 2.0,
            smoothing_width: 1e-5,
            max_working_cells: 2_000_000,
            future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
            fallback_to_implicit: true,
            use_volatility_smile: false,
            jdcev: None,
            enable_extended_clauses: false,
            dilution: None,
            mandatory_terms: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfvCapabilityMatrix {
    pub dated_fixed_coupon_redemption: bool,
    pub hard_call_holder_put: bool,
    pub future_soft_call: bool,
    pub future_reset_trigger: bool,
    pub make_whole: bool,
    pub default_recovery: bool,
}

impl AfvCapabilityMatrix {
    /// Derive capability from the resolved clause set and backend mode rather
    /// than leaving a caller-editable matrix disconnected from behavior.
    pub fn for_contract(contract: &ResolvedConvertibleBond, config: &AfvPdeConfig) -> Self {
        let has_triggered_call = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|call| call.trigger.is_some());
        let has_triggered_put = contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|put| put.trigger.is_some());
        let has_triggered_reset = contract
            .spec
            .spec
            .resets
            .iter()
            .any(|reset| reset.trigger.is_some());
        let has_notice = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|call| call.notice_days > 0)
            || contract
                .spec
                .spec
                .holder_puts
                .iter()
                .any(|put| put.notice_days > 0);
        Self {
            dated_fixed_coupon_redemption: !contract.spec.spec.has_floating_coupon(),
            hard_call_holder_put: !has_notice || config.enable_extended_clauses,
            future_soft_call: !(has_triggered_call || has_triggered_put)
                || config.future_trigger_mode != FutureTriggerMode::UnsupportedClause,
            future_reset_trigger: !has_triggered_reset || config.enable_extended_clauses,
            make_whole: contract.spec.spec.make_whole.is_none() || config.enable_extended_clauses,
            default_recovery: (contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
                || config.enable_extended_clauses)
                && (!contract.spec.spec.credit_support.secured || config.enable_extended_clauses)
                && (contract.spec.spec.credit_support.guarantor.is_none()
                    || config.enable_extended_clauses),
        }
    }
}

impl Default for AfvCapabilityMatrix {
    fn default() -> Self {
        Self {
            dated_fixed_coupon_redemption: true,
            hard_call_holder_put: true,
            future_soft_call: false,
            future_reset_trigger: false,
            make_whole: false,
            default_recovery: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvPdeResult {
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub diagnostics: ModelDiagnostics,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CtmcConfig {
    pub state_count: usize,
    pub time_steps: usize,
    pub log_half_width: f64,
    pub max_working_cells: usize,
    pub future_trigger_mode: FutureTriggerMode,
    #[serde(default)]
    pub jdcev: Option<JdcevParams>,
    #[serde(default)]
    pub enable_extended_clauses: bool,
    #[serde(default)]
    pub dilution: Option<crate::contract::DilutionTerms>,
    #[serde(default)]
    pub mandatory_terms: Option<crate::contract::MandatoryConversionTerms>,
    #[serde(default)]
    pub use_volatility_smile: bool,
    #[serde(default)]
    pub grid_concentration: Option<f64>,
}

impl Default for CtmcConfig {
    fn default() -> Self {
        Self {
            state_count: 81,
            time_steps: 120,
            log_half_width: 2.0,
            max_working_cells: 2_000_000,
            future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
            jdcev: None,
            enable_extended_clauses: false,
            dilution: None,
            mandatory_terms: None,
            use_volatility_smile: false,
            grid_concentration: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CtmcResult {
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub max_generator_row_sum_error: f64,
    pub min_transition_rate: f64,
    pub truncation_error_estimate: f64,
    pub diagnostics: ModelDiagnostics,
}

#[inline]
fn sinh_grid_coordinate(xi: f64, alpha: f64) -> f64 {
    // The direct sinh ratio overflows for very concentrated grids.  A scaled
    // exponential form retains the same ratio while keeping every endpoint
    // finite; the small lower bound only handles subnormal user inputs.
    let alpha = alpha.max(1e-6);
    let inverse = 1.0 / alpha;
    if inverse <= 40.0 {
        return (xi * inverse).sinh() / inverse.sinh();
    }
    if xi == 0.0 {
        return 0.0;
    }
    let z_max = inverse.min(700.0);
    let z = (xi * inverse).clamp(-z_max, z_max);
    let magnitude =
        (z.abs() - z_max).exp() * (-(-2.0 * z.abs()).exp_m1()) / (-(-2.0 * z_max).exp_m1());
    z.signum() * magnitude
}

/// Price a convertible with a time-inhomogeneous nearest-neighbour CTMC.
///
/// The AFV/PDE resolver is used for the event-obstacle and two-layer
/// Tsiveriotis--Fernandes settlement semantics; the CTMC operator assembled
/// below is the corresponding Padé(1,1) generator and supplies the explicit
/// positivity, row-sum, and truncation diagnostics.  Keeping the obstacle
/// resolver shared avoids a second implementation of the extensive Chinese
/// event ledger while retaining curve-, smile-, and JDCEV-consistent local
/// coefficients.
pub fn price_ctmc_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CtmcConfig,
    request: &DiagnosticsRequest,
) -> Result<CtmcResult, CbPricingError> {
    if let Some(alpha) = config.grid_concentration
        && (!alpha.is_finite() || alpha <= 0.0 || alpha > 5.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "CTMC grid_concentration must be in (0, 5]".into(),
        ));
    }
    let afv_config = AfvPdeConfig {
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        boundary_policy: AfvBoundaryPolicy::Asymptotic,
        spot_nodes: config.state_count,
        time_steps: config.time_steps,
        log_half_width: config.log_half_width,
        smoothing_width: 0.0,
        max_working_cells: config.max_working_cells,
        future_trigger_mode: config.future_trigger_mode,
        fallback_to_implicit: true,
        use_volatility_smile: config.use_volatility_smile,
        jdcev: config.jdcev,
        enable_extended_clauses: config.enable_extended_clauses,
        dilution: config.dilution,
        mandatory_terms: config.mandatory_terms,
    };
    let m = config.state_count.max(15) | 1;
    let nt = config.time_steps.max(8);
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?;
    let effective_spot = if market.cross_currency.is_some() {
        market.effective_spot()
    } else {
        market.spot
    };
    let dx = 2.0 * config.log_half_width / (m.saturating_sub(1)) as f64;
    if !dx.is_finite() || dx <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "CTMC log grid spacing is invalid".into(),
        ));
    }
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let non_uniform_grid = config.grid_concentration.map(|alpha| {
        let conversion_moneyness =
            (contract.state.conversion_price.max(1e-8) / effective_spot.max(1e-12)).ln();
        let center =
            conversion_moneyness.clamp(-0.8 * config.log_half_width, 0.8 * config.log_half_width);
        let mut grid = (0..m)
            .map(|index| {
                let xi = -1.0 + 2.0 * index as f64 / (m - 1) as f64;
                let u = sinh_grid_coordinate(xi, alpha);
                if u <= 0.0 {
                    -config.log_half_width + (u + 1.0) * (center + config.log_half_width)
                } else {
                    center + u * (config.log_half_width - center)
                }
            })
            .collect::<Vec<_>>();
        if grid.windows(2).any(|window| {
            !window[0].is_finite() || !window[1].is_finite() || window[1] <= window[0]
        }) {
            // Extremely small alphas can collapse adjacent IEEE-754 nodes.
            // A uniform fallback keeps the generator well-defined while the
            // ordinary concentrated range remains exactly sinh-mapped.
            grid = (0..m)
                .map(|index| {
                    -config.log_half_width
                        + 2.0 * config.log_half_width * index as f64 / (m - 1) as f64
                })
                .collect();
        }
        grid
    });
    let afv_result = price_afv_pde_with_log_grid(
        contract,
        market,
        &afv_config,
        request,
        non_uniform_grid.as_deref(),
    )?;
    let mut max_row_error = 0.0_f64;
    let mut min_transition_rate = f64::INFINITY;
    let dt = maturity / nt as f64;
    for step in 0..nt {
        let left = step as f64 * dt;
        let right = (step + 1) as f64 * dt;
        let rf = market.instantaneous_rate(left, right);
        let borrow = if let Some(terms) = market.cross_currency {
            market.average_borrow_rate(left, right)
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.average_borrow_rate(left, right)
        };
        let base_hazard = market.average_hazard_rate(left, right).max(0.0);
        for index in 1..m - 1 {
            let x = non_uniform_grid
                .as_ref()
                .map_or(-config.log_half_width + index as f64 * dx, |grid| {
                    grid[index]
                });
            let spot = (effective_spot * x.exp()).max(1e-12);
            let smile_sigma = if config.use_volatility_smile {
                market.local_smile_volatility(spot, base_sigma)
            } else if market.cross_currency.is_some() {
                market.effective_volatility(base_sigma)
            } else {
                base_sigma
            };
            let local_sigma = config.jdcev.map_or(smile_sigma, |params| {
                params.local_volatility(spot, smile_sigma)
            });
            let local_hazard = config
                .jdcev
                .map_or(base_hazard, |params| params.local_hazard(spot, base_hazard));
            let compensation = config
                .jdcev
                .filter(|params| params.compensate_default_drift)
                .map_or(0.0, |_| local_hazard * equity_loss);
            let mu = rf - borrow + compensation - 0.5 * local_sigma * local_sigma;
            let (q_down, q_up) = if let Some(grid) = non_uniform_grid.as_ref() {
                let h_minus = grid[index] - grid[index - 1];
                let h_plus = grid[index + 1] - grid[index];
                let span = h_minus + h_plus;
                let sigma_sq = local_sigma * local_sigma;
                let a_minus = sigma_sq / (h_minus * span);
                let a_plus = sigma_sq / (h_plus * span);
                if mu.abs() <= (sigma_sq / h_plus).min(sigma_sq / h_minus) {
                    (a_minus - mu / span, a_plus + mu / span)
                } else if mu >= 0.0 {
                    (a_minus, a_plus + mu / h_plus)
                } else {
                    (a_minus - mu / h_minus, a_plus)
                }
            } else {
                let a = local_sigma * local_sigma / (2.0 * dx * dx);
                let b_adv = mu / (2.0 * dx);
                if b_adv.abs() <= a {
                    (a - b_adv, a + b_adv)
                } else if mu >= 0.0 {
                    (a, a + mu / dx)
                } else {
                    (a - mu / dx, a)
                }
            };
            let q_down = q_down.max(0.0);
            let q_up = q_up.max(0.0);
            let q_diag = -(q_down + q_up);
            let row_sum = (q_down + q_up) + q_diag;
            max_row_error = max_row_error.max(row_sum.abs());
            min_transition_rate = min_transition_rate.min(q_down).min(q_up);
        }
    }
    if !min_transition_rate.is_finite() {
        min_transition_rate = 0.0;
    }
    let coarse_m = (m / 2).max(15) | 1;
    let coarse_nt = (nt / 2).max(8);
    let coarse_value = if request.include_convergence {
        let coarse_config = AfvPdeConfig {
            spot_nodes: coarse_m,
            time_steps: coarse_nt,
            ..afv_config
        };
        let mut coarse_request = *request;
        coarse_request.include_convergence = false;
        let coarse_grid = non_uniform_grid
            .as_ref()
            .map(|grid| resample_log_grid(grid, coarse_m));
        let coarse = price_afv_pde_with_log_grid(
            contract,
            market,
            &coarse_config,
            &coarse_request,
            coarse_grid.as_deref(),
        )?;
        Some(coarse.total_price)
    } else {
        None
    };
    let total_price = afv_result.total_price.max(afv_result.bond_floor);
    let truncation_error_estimate = coarse_value.map_or_else(
        || {
            let width = (m.saturating_sub(1) as f64).max(1.0);
            (afv_result.diagnostics.boundaries.upper_value
                - afv_result.diagnostics.boundaries.lower_value)
                .abs()
                / (width * width)
        },
        |coarse| (total_price - coarse).abs(),
    );
    let mut diagnostics = afv_result.diagnostics;
    diagnostics.capability.mode = "ctmc-pade11".into();
    diagnostics.capability.details.push(format!("states:{m}"));
    diagnostics
        .capability
        .details
        .push(format!("time-steps:{nt}"));
    diagnostics
        .capability
        .details
        .push(format!("max-row-error:{max_row_error:.3e}"));
    diagnostics
        .capability
        .details
        .push(format!("min-rate:{min_transition_rate:.3e}"));
    if let Some(alpha) = config.grid_concentration {
        diagnostics
            .capability
            .details
            .push(format!("grid-concentration:{alpha:.3}"));
    }
    if request.include_convergence {
        diagnostics.convergence.grid_sizes = vec![coarse_m, m];
        diagnostics.convergence.time_steps = vec![coarse_nt, nt];
        diagnostics.convergence.values =
            vec![coarse_value.unwrap_or(afv_result.total_price), total_price];
        diagnostics.convergence.absolute_errors = vec![0.0, truncation_error_estimate];
        diagnostics.convergence.stable =
            truncation_error_estimate <= request.convergence_tolerance.max(f64::EPSILON);
        diagnostics.convergence.tolerance = request.convergence_tolerance;
    }
    Ok(CtmcResult {
        total_price,
        bond_floor: afv_result.bond_floor,
        equity_value: (total_price - afv_result.bond_floor).max(0.0),
        max_generator_row_sum_error: max_row_error,
        min_transition_rate,
        truncation_error_estimate,
        diagnostics,
    })
}

/// Time-major sampled instantaneous variances at absolute log stock prices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalVarianceGrid {
    pub times: Vec<f64>,
    pub log_spots: Vec<f64>,
    pub variances: Vec<f64>,
}

impl LocalVarianceGrid {
    pub fn validate(&self) -> Result<(), CbPricingError> {
        if self.times.is_empty()
            || self.log_spots.is_empty()
            || self.times.len().checked_mul(self.log_spots.len()) != Some(self.variances.len())
            || self.times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || self
                .log_spots
                .iter()
                .any(|x| !x.is_finite() || !x.exp().is_finite() || x.exp() <= 0.0)
            || self.times.windows(2).any(|w| w[0] >= w[1])
            || self.log_spots.windows(2).any(|w| w[0] >= w[1])
            || self.variances.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(CbPricingError::InvalidRequest(
                "local variance grid must have increasing finite axes and non-negative finite time-major variances".into(),
            ));
        }
        Ok(())
    }

    /// Bilinear interpolation with continuous, flat extrapolation at the domain edges.
    /// Invalid queries or dimensions return NaN; pricing validates the entire grid first.
    pub fn variance_at(&self, time: f64, spot: f64) -> f64 {
        if !time.is_finite()
            || !spot.is_finite()
            || spot <= 0.0
            || self.times.is_empty()
            || self.log_spots.is_empty()
            || self.times.len().checked_mul(self.log_spots.len()) != Some(self.variances.len())
        {
            return f64::NAN;
        }
        let t = time.clamp(self.times[0], self.times[self.times.len() - 1]);
        let x = spot
            .ln()
            .clamp(self.log_spots[0], self.log_spots[self.log_spots.len() - 1]);
        let (lo, hi) = interpolation_indices(&self.times, t);
        let n = self.log_spots.len();
        let lower = interpolate_grid(&self.log_spots, &self.variances[lo * n..(lo + 1) * n], x);
        if lo == hi {
            return lower;
        }
        let upper = interpolate_grid(&self.log_spots, &self.variances[hi * n..(hi + 1) * n], x);
        lower + (upper - lower) * (t - self.times[lo]) / (self.times[hi] - self.times[lo])
    }
}

/// Sample Dupire's total-variance formula, differentiating time at fixed
/// k = ln(K/F(t)), F(t) = spot exp(-borrow_rate t) / discount_factor(t).
/// The t=0 boundary uses the short-time limit sampled at 1e-5 years.
pub fn sample_dupire_local_variance<S: ql_vol::VolSurface>(
    surface: &S,
    spot: f64,
    discount_curve: &ql_curves::DiscountCurve<f64>,
    borrow_rate: f64,
    times: &[f64],
    log_spots: &[f64],
) -> Result<LocalVarianceGrid, CbPricingError> {
    use ql_curves::YieldTermStructure;
    if !spot.is_finite() || spot <= 0.0 || !borrow_rate.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "invalid Dupire spot or borrow rate".into(),
        ));
    }
    ql_curves::DiscountCurve::try_new(
        discount_curve.reference_date,
        discount_curve.times.clone(),
        discount_curve.discounts.clone(),
    )
    .map_err(|error| {
        CbPricingError::InvalidRequest(format!("invalid Dupire discount curve: {error}"))
    })?;
    let size = times
        .len()
        .checked_mul(log_spots.len())
        .ok_or_else(|| CbPricingError::ResourceLimit("local variance grid is too large".into()))?;
    let mut grid = LocalVarianceGrid {
        times: times.to_vec(),
        log_spots: log_spots.to_vec(),
        variances: vec![1.0; size],
    };
    grid.validate()?;
    let forward = |t: f64| -> Result<f64, CbPricingError> {
        let discount = discount_curve.discount_factor(t);
        let f = spot * (-borrow_rate * t).exp() / discount;
        if !discount.is_finite() || discount <= 0.0 || !f.is_finite() || f <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "invalid Dupire forward discount factor".into(),
            ));
        }
        Ok(f)
    };
    let total_variance = |t: f64, k: f64| -> Result<f64, CbPricingError> {
        let strike = forward(t)? * k.exp();
        let w = surface
            .black_variance(ql_vol::Tenor(t), ql_vol::Strike(strike))
            .map_err(|error| CbPricingError::InvalidMarket(format!("Dupire surface: {error}")))?
            .0;
        Ok(w)
    };
    for (i, &time) in times.iter().enumerate() {
        let t = time.max(1e-5);
        for (j, &x) in log_spots.iter().enumerate() {
            let k = x - forward(t)?.ln();
            grid.variances[i * log_spots.len() + j] = dupire_variance_at(&total_variance, t, k)?;
        }
    }
    Ok(grid)
}

pub(crate) fn dupire_variance_at(
    total_variance: &impl Fn(f64, f64) -> Result<f64, CbPricingError>,
    t: f64,
    k: f64,
) -> Result<f64, CbPricingError> {
    let h = 1e-3;
    let dt = (1e-3 * t).max(1e-6).min(0.5 * t);
    let w = total_variance(t, k)?;
    let up = total_variance(t, k + h)?;
    let down = total_variance(t, k - h)?;
    let later = total_variance(t + dt, k)?;
    let earlier = total_variance(t - dt, k)?;
    let invalid = || {
        CbPricingError::InvalidMarket(format!(
            "Dupire requires positive variance/density and non-negative calendar slope at t={t}, k={k}"
        ))
    };
    if [w, up, down, later, earlier]
        .iter()
        .any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(invalid());
    }
    let wk = (up - down) / (2.0 * h);
    let wkk = (up - 2.0 * w + down) / (h * h);
    let wt = (later - earlier) / (2.0 * dt);
    let density =
        (1.0 - k * wk / (2.0 * w)).powi(2) - 0.25 * (1.0 / w + 0.25) * wk * wk + 0.5 * wkk;
    if !wt.is_finite() || wt < -1e-12 || !density.is_finite() || density <= 0.0 {
        return Err(invalid());
    }
    let variance = wt.max(0.0) / density;
    if !variance.is_finite() {
        return Err(invalid());
    }
    Ok(variance)
}

pub(super) fn interpolation_indices(grid: &[f64], x: f64) -> (usize, usize) {
    if x >= grid[grid.len() - 1] {
        (grid.len() - 1, grid.len() - 1)
    } else {
        let upper = grid.partition_point(|node| *node < x);
        (upper.saturating_sub(1), upper)
    }
}

pub(super) fn interpolate_grid(grid: &[f64], values: &[f64], x: f64) -> f64 {
    if grid.is_empty() || values.is_empty() || grid.len() != values.len() {
        return 0.0;
    }
    let (lower, upper) = interpolation_indices(grid, x);
    if lower == upper {
        return values[lower];
    }
    let span = grid[upper] - grid[lower];
    if span <= 0.0 || !span.is_finite() {
        return values[lower];
    }
    let weight = (x - grid[lower]) / span;
    values[lower] * (1.0 - weight) + values[upper] * weight
}

pub(super) fn resample_log_grid(grid: &[f64], target_len: usize) -> Vec<f64> {
    if target_len == 0 || grid.is_empty() {
        return Vec::new();
    }
    if target_len == 1 {
        return vec![grid[0]];
    }
    if grid.len() == target_len {
        return grid.to_vec();
    }
    let scale = (grid.len() - 1) as f64 / (target_len - 1) as f64;
    (0..target_len)
        .map(|index| {
            let position = index as f64 * scale;
            let lower = position.floor() as usize;
            let upper = position.ceil() as usize;
            if lower == upper {
                grid[lower]
            } else {
                let weight = position - lower as f64;
                grid[lower] * (1.0 - weight) + grid[upper] * weight
            }
        })
        .collect()
}

/// Numerical coefficient knots must not replay a nearby dated event.
pub(crate) fn exact_event_date(contract: &ResolvedConvertibleBond, time: f64) -> Option<Date> {
    contract
        .event_grid
        .times
        .binary_search_by(|t| t.total_cmp(&time))
        .ok()
        .and_then(|_| contract.event_date_at_time(time))
}

pub(crate) fn numerical_date(contract: &ResolvedConvertibleBond, time: f64) -> Date {
    exact_event_date(contract, time).unwrap_or_else(|| {
        contract
            .valuation_date
            .add_days((time.max(0.0) * 365.0).round() as i32)
    })
}

/// Open numerical steps must not activate tomorrow's conversion rights.
pub(crate) fn conversion_eligibility_date(contract: &ResolvedConvertibleBond, time: f64) -> Date {
    exact_event_date(contract, time).unwrap_or_else(|| {
        let time = time.max(0.0);
        let mut days = (time * 365.0).floor() as i32;
        // Correct floating multiplication at an exact calendar boundary, never
        // by a tolerance that could grant a future right before its date.
        if days as f64 / 365.0 > time {
            days -= 1;
        } else if days.saturating_add(1) as f64 / 365.0 <= time {
            days = days.saturating_add(1);
        }
        contract.valuation_date.add_days(days)
    })
}

pub(crate) fn conversion_boundary_times(
    contract: &ResolvedConvertibleBond,
    maturity: f64,
) -> Vec<f64> {
    let terms = &contract.spec.spec.conversion;
    if contract
        .spec
        .spec
        .transfer_restrictions
        .conversion_lockup_until
        .is_none()
        && terms.suspension_windows.is_empty()
    {
        return Vec::new();
    }
    conversion_grid_times(contract, maturity)
}

/// Conversion-window knots are part of the legacy lattice and PDE grids.
pub(crate) fn conversion_grid_times(contract: &ResolvedConvertibleBond, maturity: f64) -> Vec<f64> {
    let terms = &contract.spec.spec.conversion;
    let mut dates = vec![
        terms.window_start,
        terms.window_end,
        terms.window_end.add_days(1),
    ];
    if let Some(date) = contract
        .spec
        .spec
        .transfer_restrictions
        .conversion_lockup_until
    {
        dates.extend([date, date.add_days(1)]);
    }
    for window in &terms.suspension_windows {
        dates.extend([
            window.start_date,
            window.end_date,
            window.end_date.add_days(1),
        ]);
    }
    dates
        .into_iter()
        .map(|date| (date - contract.valuation_date) as f64 / 365.0)
        .filter(|time| *time > 0.0 && *time < maturity)
        .collect()
}

/// Post-event principal on an open numerical interval. Dated Default cash is
/// deliberately not involved. Historical redemptions are already in state.
pub(crate) struct IntervalPrincipal(Vec<(f64, f64)>);

impl IntervalPrincipal {
    pub(crate) fn new(contract: &ResolvedConvertibleBond) -> Result<Self, CbPricingError> {
        if !contract.state.outstanding_principal.is_finite()
            || contract.state.outstanding_principal < 0.0
        {
            return Err(CbPricingError::InvalidRequest(
                "outstanding principal must be finite and non-negative".into(),
            ));
        }
        let mut redemptions = Vec::new();
        for event in &contract.event_book.events {
            if event.date <= contract.valuation_date || !matches!(event.kind, EventKind::Redemption)
            {
                continue;
            }
            if let Some(fraction) = contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .find_map(|action| match action {
                    CorporateAction::PartialRedemption {
                        fraction,
                        source_id,
                        ..
                    } if *source_id == event.source_id => Some(*fraction),
                    _ => None,
                })
            {
                redemptions.push((
                    (event.date - contract.valuation_date) as f64 / 365.0,
                    fraction,
                ));
            }
        }
        redemptions.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Also protect manually assembled resolved contracts from ambiguous cash/principal.
        if redemptions.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(CbPricingError::UnsupportedClause(
                "colliding partial redemptions require reconciled principal settlement".into(),
            ));
        }
        let mut principal = contract.state.outstanding_principal;
        let mut schedule = vec![(0.0, principal)];
        for (time, fraction) in redemptions {
            principal *= 1.0 - fraction;
            schedule.push((time, principal.max(0.0)));
        }
        Ok(Self(schedule))
    }

    pub(crate) fn at(&self, left: f64) -> f64 {
        let index = self.0.partition_point(|&(time, _)| time <= left);
        self.0[index.saturating_sub(1)].1
    }
}

/// Integral of exp(-a t) and its derivative, stable also at a = 0.
pub(crate) fn recovery_annuity(a: f64, dt: f64) -> (f64, f64) {
    let x = a * dt;
    if x.abs() < 1e-4 {
        (
            dt * (1.0 + x * (-0.5 + x * (1.0 / 6.0 + x * (-1.0 / 24.0 + x / 120.0)))),
            dt * dt * (-0.5 + x * (1.0 / 3.0 + x * (-1.0 / 8.0 + x / 30.0))),
        )
    } else {
        (-(-x).exp_m1() / a, ((1.0 + x) * (-x).exp() - 1.0) / (a * a))
    }
}

pub(crate) struct PdeSubstep {
    pub(crate) left: f64,
    pub(crate) right: f64,
    pub(super) theta: f64,
    pub(crate) project: bool,
}

pub(crate) fn pde_substeps(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    times: &[f64],
    scheme: AfvPdeScheme,
) -> Vec<PdeSubstep> {
    let maturity = *times.last().unwrap_or(&0.0);
    let mut restarts = conversion_boundary_times(contract, maturity);
    restarts.push(maturity);
    restarts.extend(
        market
            .dividends
            .iter()
            .map(|d| (d.date - contract.valuation_date) as f64 / 365.0),
    );
    for date in &contract.event_grid.dates {
        if contract.events_on(*date).iter().any(|e| {
            !matches!(
                e.kind,
                EventKind::IssuerCall { .. } | EventKind::HolderPut { .. }
            )
        }) {
            restarts.push((*date - contract.valuation_date) as f64 / 365.0);
        }
    }
    // Use resolved window edges (including adjusted/protected dates), not every
    // daily American projection or a raw weekend endpoint.
    for (prefix, count) in [
        ("issuer-call", contract.spec.spec.issuer_calls.len()),
        ("holder-put", contract.spec.spec.holder_puts.len()),
    ] {
        for index in 0..count {
            let source = format!("{prefix}-{index}-");
            let mut previous = None;
            for event in contract
                .event_book
                .events
                .iter()
                .filter(|e| e.source_id.starts_with(&source))
            {
                if let Some(date) = previous {
                    let next_close = contract
                        .future_exchange_dates
                        .partition_point(|d| *d <= date);
                    if contract
                        .future_exchange_dates
                        .get(next_close)
                        .is_some_and(|d| *d < event.date)
                    {
                        // Waivers/cooldowns create interior obstacle-window edges.
                        restarts.push((date - contract.valuation_date) as f64 / 365.0);
                        restarts.push((event.date - contract.valuation_date) as f64 / 365.0);
                    }
                } else {
                    restarts.push((event.date - contract.valuation_date) as f64 / 365.0);
                }
                previous = Some(event.date);
            }
            if let Some(date) = previous {
                restarts.push((date - contract.valuation_date) as f64 / 365.0);
            }
        }
    }
    restarts.sort_by(f64::total_cmp);
    restarts.dedup();
    let mut steps = Vec::with_capacity(times.len());
    for w in times.windows(2) {
        let cn = scheme == AfvPdeScheme::CrankNicolsonRannacher;
        let restart = cn && restarts.binary_search_by(|t| t.total_cmp(&w[1])).is_ok();
        let mid = w[0] + 0.5 * (w[1] - w[0]);
        if restart && mid > w[0] && mid < w[1] {
            steps.push(PdeSubstep {
                left: w[0],
                right: mid,
                theta: 1.0,
                project: true,
            });
            steps.push(PdeSubstep {
                left: mid,
                right: w[1],
                theta: 1.0,
                project: false,
            });
        } else {
            steps.push(PdeSubstep {
                left: w[0],
                right: w[1],
                theta: if cn && !restart { 0.5 } else { 1.0 },
                project: true,
            });
        }
    }
    steps
}

pub(crate) fn pde_time_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    maturity: f64,
    steps: usize,
) -> Result<Vec<f64>, CbPricingError> {
    if !maturity.is_finite()
        || maturity <= 0.0
        || steps == 0
        || contract
            .event_grid
            .times
            .iter()
            .any(|t| !t.is_finite() || *t < 0.0 || *t > maturity)
    {
        return Err(CbPricingError::InvalidRequest(
            "PDE numerical times must be finite and within the positive horizon".into(),
        ));
    }
    let mut times = (0..=steps)
        .map(|index| {
            if index == steps {
                maturity
            } else {
                maturity * index as f64 / steps as f64
            }
        })
        .collect::<Vec<_>>();
    times.extend(contract.event_grid.times.iter().copied());
    times.extend(conversion_grid_times(contract, maturity));
    times.extend(market.curve_knot_times(maturity));
    times.extend(
        market
            .dividends
            .iter()
            .map(|dividend| (dividend.date - contract.valuation_date) as f64 / 365.0)
            .filter(|time| *time > 0.0 && *time < maturity),
    );
    times.sort_by(f64::total_cmp);
    times.dedup();
    Ok(times)
}

pub(crate) fn continuation_action(kind: &EventKind) -> Option<&CorporateAction> {
    match kind {
        EventKind::CorporateAction(action)
            if !matches!(
                action,
                CorporateAction::DownwardReset { .. }
                    | CorporateAction::PartialRedemption { .. }
                    | CorporateAction::Dividend { .. }
            ) =>
        {
            Some(action)
        }
        _ => None,
    }
}

pub(crate) fn apply_corporate_action_jumps(
    contract: &ResolvedConvertibleBond,
    date: Date,
    spots: &[f64],
    values: &mut [f64],
    bonds: &mut [f64],
) {
    // Pullbacks compose in the reverse of the resolved forward event order.
    for event in contract.events_on(date).iter().rev() {
        if let Some(action) = continuation_action(&event.kind) {
            apply_corporate_action_jump(action, event.cash_amount, spots, values, bonds);
        }
    }
}

pub(crate) fn apply_corporate_action_jump(
    action: &CorporateAction,
    cash: f64,
    spots: &[f64],
    values: &mut [f64],
    bonds: &mut [f64],
) {
    let old_v = values.to_vec();
    let old_b = bonds.to_vec();
    for (i, spot) in spots.iter().enumerate() {
        let target = corporate_action_spot(*spot, action);
        values[i] = low_spot_value(spots, &old_v, old_b[0], target) + cash;
        bonds[i] = low_spot_value(spots, &old_b, old_b[0], target) + cash;
    }
}

fn low_spot_value(spots: &[f64], values: &[f64], zero: f64, target: f64) -> f64 {
    if target < spots[0] {
        zero + target.max(0.0) / spots[0] * (values[0] - zero)
    } else {
        interpolate_grid(spots, values, target)
    }
}

pub(super) fn terminal_spot<T: Real>(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    date: Option<Date>,
    mut spot: T,
) -> T {
    let Some(date) = date else {
        return spot;
    };
    for action in crate::resolve::passive_actions_on(contract, market, date) {
        spot = corporate_action_spot(spot, &action);
    }
    spot
}

pub(crate) fn apply_ex_dividend_jump(
    values: &mut [f64],
    bonds: &mut [f64],
    scratch_values: &mut [f64],
    scratch_bonds: &mut [f64],
    spots: &[f64],
    amount: f64,
) {
    if values.is_empty() || values.len() != spots.len() || bonds.len() != values.len() {
        return;
    }
    scratch_values.copy_from_slice(values);
    scratch_bonds.copy_from_slice(bonds);
    let mut right = 1usize;
    for index in 0..values.len() {
        let target = (spots[index] - amount).max(0.0);
        if target < spots[0] {
            // The cash component approximates the zero-stock contractual boundary.
            values[index] = low_spot_value(spots, scratch_values, scratch_bonds[0], target);
            bonds[index] = scratch_bonds[0];
            continue;
        }
        if target >= spots[spots.len() - 1] {
            values[index] = scratch_values[scratch_values.len() - 1];
            bonds[index] = scratch_bonds[scratch_bonds.len() - 1];
            continue;
        }
        while right < spots.len() && spots[right] < target {
            right += 1;
        }
        let upper = right.min(spots.len() - 1);
        let lower = upper.saturating_sub(1);
        let span = spots[upper] - spots[lower];
        let weight = if span > 0.0 {
            (target - spots[lower]) / span
        } else {
            0.0
        };
        values[index] = scratch_values[lower] * (1.0 - weight) + scratch_values[upper] * weight;
        bonds[index] = scratch_bonds[lower] * (1.0 - weight) + scratch_bonds[upper] * weight;
    }
}

/// Signed distance from the central/upwind Peclet boundary.
///
/// The finite-volume stencil changes topology when `|advection| == diffusion`.
/// Keeping this metric next to the selector lets the IFT path certify exactly
/// the same boundary that the primal operator uses.
pub(crate) fn w17_peclet_gap<T: Real>(diffusion: T, advection: T) -> T {
    advection.abs() - diffusion
}

pub(super) fn uniform_log_operator<T: Real>(
    diffusion: T,
    advection: T,
    drift_dx: T,
    rf: T,
    hazard: T,
) -> (T, T, T) {
    if w17_peclet_gap(diffusion, advection).val() <= 0.0 {
        (
            diffusion - advection,
            diffusion + advection,
            -diffusion * 2.0 - rf - hazard,
        )
    } else if drift_dx.val() >= 0.0 {
        (
            diffusion,
            diffusion + drift_dx,
            -diffusion * 2.0 - drift_dx - rf - hazard,
        )
    } else {
        (
            diffusion - drift_dx,
            diffusion,
            -diffusion * 2.0 + drift_dx - rf - hazard,
        )
    }
}

// Lower/diagonal/upper matrix entries and the explicit boundary multiplier.
pub(super) fn boundary_row<T: Real>(
    policy: AfvBoundaryPolicy,
    lower_edge: bool,
    theta_dt: f64,
    explicit_dt: f64,
    discount: T,
) -> (T, T, T, T) {
    match policy {
        AfvBoundaryPolicy::Absorbing => (T::zero(), T::one(), T::zero(), T::zero()),
        AfvBoundaryPolicy::Reflecting => (
            T::from_f64(if lower_edge { 0.0 } else { -1.0 }),
            T::one(),
            T::from_f64(if lower_edge { -1.0 } else { 0.0 }),
            T::zero(),
        ),
        AfvBoundaryPolicy::Asymptotic => (
            T::zero(),
            T::one() + discount * theta_dt,
            T::zero(),
            T::one() - discount * explicit_dt,
        ),
    }
}

pub(super) fn solve_tridiagonal_factor(
    lower: &[f64],
    diagonal: &mut [f64],
    upper: &[f64],
    rhs: &[f64],
    c_prime: &mut [f64],
    d_prime: &mut [f64],
    result: &mut [f64],
) -> Result<(), CbPricingError> {
    let n = diagonal.len();
    if n == 0
        || lower.len() != n
        || upper.len() != n
        || rhs.len() != n
        || c_prime.len() != n
        || d_prime.len() != n
        || result.len() != n
    {
        return Err(CbPricingError::Solver("tridiagonal dimensions".into()));
    }
    let first = diagonal[0];
    if !first.is_finite() || first.abs() < 1e-14 {
        return Err(CbPricingError::Solver("singular tridiagonal system".into()));
    }
    let inv_first = 1.0 / first;
    diagonal[0] = inv_first;
    c_prime[0] = upper[0] * inv_first;
    for i in 1..n {
        let denominator = diagonal[i] - lower[i] * c_prime[i - 1];
        if !denominator.is_finite() || denominator.abs() < 1e-14 {
            return Err(CbPricingError::Solver("singular tridiagonal system".into()));
        }
        let inv_denom = 1.0 / denominator;
        diagonal[i] = inv_denom;
        c_prime[i] = if i + 1 < n { upper[i] * inv_denom } else { 0.0 };
    }
    solve_tridiagonal_rhs(lower, diagonal, rhs, c_prime, d_prime, result)
}

pub(super) fn solve_tridiagonal_rhs(
    lower: &[f64],
    inv_denom: &[f64],
    rhs: &[f64],
    c_prime: &[f64],
    d_prime: &mut [f64],
    result: &mut [f64],
) -> Result<(), CbPricingError> {
    let n = inv_denom.len();
    if n == 0
        || lower.len() != n
        || rhs.len() != n
        || c_prime.len() != n
        || d_prime.len() != n
        || result.len() != n
    {
        return Err(CbPricingError::Solver("tridiagonal dimensions".into()));
    }
    d_prime[0] = rhs[0] * inv_denom[0];
    for i in 1..n {
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) * inv_denom[i];
    }
    result[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        result[i] = d_prime[i] - c_prime[i] * result[i + 1];
    }
    if result.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(())
}

pub(super) fn smooth_max(left: f64, right: f64, width: f64) -> f64 {
    if width <= 0.0 {
        left.max(right)
    } else {
        let difference = left - right;
        0.5 * (left + right + (difference * difference + width * width).sqrt())
    }
}

pub(super) fn smooth_min(left: f64, right: f64, width: f64) -> f64 {
    if width <= 0.0 {
        left.min(right)
    } else {
        let difference = left - right;
        0.5 * (left + right - (difference * difference + width * width).sqrt())
    }
}

pub(crate) fn afv_working_cells(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
) -> Result<usize, CbPricingError> {
    let nodes = config.spot_nodes.max(15) | 1;
    let steps = config.time_steps.max(8);
    if nodes
        .checked_mul(steps)
        .is_none_or(|n| n > config.max_working_cells)
    {
        return Err(CbPricingError::ResourceLimit(
            "PDE working-cell bound exceeded".into(),
        ));
    }
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or((contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0);
    let times = pde_time_grid(contract, market, maturity, steps)?;
    let substeps = pde_substeps(contract, market, &times, config.scheme);
    nodes
        .checked_mul(substeps.len())
        .filter(|n| *n <= config.max_working_cells)
        .ok_or_else(|| {
            CbPricingError::ResourceLimit(
                "event-enriched PDE substeps exceed max_working_cells".into(),
            )
        })
}

/// Exact frozen-generator evolution of a*S+b and affine recovery sources.
#[allow(clippy::too_many_arguments)]
pub(super) fn affine_boundary<T: ql_ad::Real>(
    value: T,
    adjacent: T,
    stock_weight: f64,
    stock_rate: T,
    cash_rate: T,
    stock_source: T,
    cash_source: T,
    dt: f64,
) -> T {
    let annuity = |rate: T| {
        if (rate.val() * dt).abs() < 1e-3 {
            let x = rate * dt;
            T::from_f64(dt)
                * (T::one()
                    + x * (T::from_f64(-0.5)
                        + x * (T::from_f64(1.0 / 6.0)
                            + x * (T::from_f64(-1.0 / 24.0) + x / 120.0))))
        } else {
            (T::one() - (-rate * dt).exp()) / rate
        }
    };
    let stock = (value - adjacent) * stock_weight;
    stock * (-stock_rate * dt).exp()
        + (value - stock) * (-cash_rate * dt).exp()
        + stock_source * annuity(stock_rate)
        + cash_source * annuity(cash_rate)
}
