//! 3D `(x_power_ou, y_power_spike, u_gas_ou)` Hundsdorfer–Verwer ADI finite-difference PIDE
//! engine for power-vs-gas spark-spread European, Bermudan, and American options
//! (`QuantLib::FdKlugeExtOUSpreadEngine` at `156c70ecb`).

use ql_curves::YieldTermStructure;
use ql_instruments::OptionType;
use ql_time::{Date, DayCounter};

use crate::CommodityError;
use crate::fd_ext_ou_jump::{
    FdExerciseStyle, FdSchemeConfig, build_exp_jump_1d_mesher, build_ou_1d_mesher,
    eval_shape_schedule, interpolate_3d_cubic, rollback_slices,
};
use crate::power_spike_processes::KlugeExtOuParams;
use crate::vpp_engine::KlugeExtOu3dOp;

/// Contract and grid specification for [`FdKlugeExtOuSpreadEngine`].
///
/// Models $\max(\pm [\text{power\_weight} \cdot S_{\text{power}}(t) - \text{heat\_rate} \cdot S_{\text{gas}}(t) - K], 0)$
/// where:
/// - $S_{\text{power}}(t) = \exp(f_{\text{power}}(t) + x_t + y_t)$ (`ExtOUWithJumpsProcess`),
/// - $S_{\text{gas}}(t) = \exp(f_{\text{gas}}(t) + u_t)$ (`ExtendedOrnsteinUhlenbeckProcess`),
/// - $dW_t^x \, dW_t^u = \rho \, dt$, and $y_t$ has compound-Poisson exponential jumps ($\lambda, \eta, \beta$).
#[derive(Clone, Debug, PartialEq)]
pub struct FdKlugeExtOuSpreadSpec {
    pub option_type: OptionType,
    /// Power basket weight (`1.0` for standard spark-spread options).
    pub power_weight: f64,
    /// Thermal heat rate $H_{\text{heat}} \ge 0$ (`AverageBasketPayoff` weights `[power_weight, -heat_rate]`).
    pub heat_rate: f64,
    /// Fixed spread strike $K$ (any finite `f64`, including zero or negative strikes).
    pub strike: f64,
    pub exercise: FdExerciseStyle,
    /// Flat continuous risk-free rate used when no `YieldTermStructure` is supplied.
    pub discount_rate: f64,
    /// Optional deterministic log-price seasonal schedule `(t, f_power(t))` (`QuantLib::PowerShape`).
    pub power_shape: Option<Vec<(f64, f64)>>,
    /// Optional deterministic log-price seasonal schedule `(t, f_gas(t))` (`QuantLib::GasShape`).
    pub gas_shape: Option<Vec<(f64, f64)>>,
    pub t_grid: usize,
    pub x_grid: usize,
    pub y_grid: usize,
    pub u_grid: usize,
    pub scheme: FdSchemeConfig,
}

impl FdKlugeExtOuSpreadSpec {
    pub fn european(
        option_type: OptionType,
        heat_rate: f64,
        strike: f64,
        maturity: f64,
        discount_rate: f64,
    ) -> Self {
        Self {
            option_type,
            power_weight: 1.0,
            heat_rate,
            strike,
            exercise: FdExerciseStyle::European { maturity },
            discount_rate,
            power_shape: None,
            gas_shape: None,
            t_grid: 25,
            x_grid: 80,
            y_grid: 20,
            u_grid: 25,
            scheme: FdSchemeConfig::hundsdorfer(),
        }
    }

    pub fn with_grids(
        mut self,
        t_grid: usize,
        x_grid: usize,
        y_grid: usize,
        u_grid: usize,
    ) -> Self {
        self.t_grid = t_grid;
        self.x_grid = x_grid;
        self.y_grid = y_grid;
        self.u_grid = u_grid;
        self
    }

    pub fn with_power_weight(mut self, power_weight: f64) -> Self {
        self.power_weight = power_weight;
        self
    }

    pub fn with_shapes(
        mut self,
        power_shape: Option<Vec<(f64, f64)>>,
        gas_shape: Option<Vec<(f64, f64)>>,
    ) -> Self {
        self.power_shape = power_shape;
        self.gas_shape = gas_shape;
        self
    }

    pub fn with_scheme(mut self, scheme: FdSchemeConfig) -> Self {
        self.scheme = scheme;
        self
    }
}

/// Valuation result and finite-difference state sensitivities at `(x0, y0, u0)` from [`FdKlugeExtOuSpreadEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdKlugeExtOuSpreadResult {
    pub npv: f64,
    /// Immediate exercise intrinsic value at `t = 0`.
    pub immediate_intrinsic: f64,
    /// `dV / dx_0` (`dV / dS_power = d_dx0 / S_power(0)`).
    pub d_dx0: f64,
    /// `dV / dy_0`.
    pub d_dy0: f64,
    /// `dV / du_0` (`dV / dS_gas = d_du0 / S_gas(0)`).
    pub d_du0: f64,
}

/// 3D Hundsdorfer–Verwer ADI PIDE spark-spread pricing engine (`QuantLib::FdKlugeExtOUSpreadEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FdKlugeExtOuSpreadEngine;

impl FdKlugeExtOuSpreadEngine {
    pub fn new() -> Self {
        Self
    }

    pub fn price(
        &self,
        process: &KlugeExtOuParams,
        spec: &FdKlugeExtOuSpreadSpec,
    ) -> Result<FdKlugeExtOuSpreadResult, CommodityError> {
        price_kluge_spread_impl(process, spec, None)
    }

    pub fn price_with_curve<Y: YieldTermStructure<f64> + ?Sized>(
        &self,
        process: &KlugeExtOuParams,
        spec: &FdKlugeExtOuSpreadSpec,
        discount_curve: &Y,
    ) -> Result<FdKlugeExtOuSpreadResult, CommodityError> {
        // Validate positive discount factor at maturity before launching 3D ADI rollback.
        let mat = extract_maturity(&spec.exercise)?;
        if mat > 0.0 {
            let df = discount_curve.discount_factor(mat);
            if !df.is_finite() || df <= 0.0 {
                return Err(CommodityError::InvalidInput(
                    "discount_curve returned non-positive or non-finite discount factor".into(),
                ));
            }
        }
        // Build wrapper trait object reference if Sized, else coerce via thin closure adapter.
        struct CurveRef<'a, C: YieldTermStructure<f64> + ?Sized>(&'a C);
        impl<C: YieldTermStructure<f64> + ?Sized> YieldTermStructure<f64> for CurveRef<'_, C> {
            fn reference_date(&self) -> Date {
                self.0.reference_date()
            }
            fn discount_factor(&self, t: f64) -> f64 {
                self.0.discount_factor(t)
            }
            fn zero_rate(&self, t: f64) -> f64 {
                self.0.zero_rate(t)
            }
            fn instantaneous_forward(&self, t: f64) -> f64 {
                self.0.instantaneous_forward(t)
            }
        }
        let cr = CurveRef(discount_curve);
        price_kluge_spread_impl(process, spec, Some(&cr))
    }

    /// Dated convenience entry point mapping calendar exercise dates onto `r_clock` year fractions
    /// from `discount_curve.reference_date()`, matching `FdKlugeExtOUSpreadEngine::calculate()`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated<Y: YieldTermStructure<f64> + ?Sized>(
        &self,
        process: &KlugeExtOuParams,
        option_type: OptionType,
        heat_rate: f64,
        strike: f64,
        exercise_dates: &[Date],
        is_american: bool,
        discount_curve: &Y,
        r_clock: &DayCounter,
        power_shape: Option<Vec<(f64, f64)>>,
        gas_shape: Option<Vec<(f64, f64)>>,
        t_grid: usize,
        x_grid: usize,
        y_grid: usize,
        u_grid: usize,
        scheme: FdSchemeConfig,
    ) -> Result<FdKlugeExtOuSpreadResult, CommodityError> {
        if exercise_dates.is_empty() {
            return Err(CommodityError::InvalidInput(
                "exercise_dates must be non-empty".into(),
            ));
        }
        let ref_date = discount_curve.reference_date();
        let mut times = Vec::with_capacity(exercise_dates.len());
        for &d in exercise_dates {
            if d < ref_date {
                return Err(CommodityError::InvalidInput(
                    "exercise date precedes discount curve reference_date".into(),
                ));
            }
            let t = r_clock.year_fraction(ref_date, d, None, None);
            if !t.is_finite() || t < 0.0 {
                return Err(CommodityError::InvalidInput(
                    "invalid day-counter year fraction on exercise date".into(),
                ));
            }
            times.push(t);
        }
        let exercise = if is_american {
            if times.len() > 2 {
                return Err(CommodityError::InvalidInput(
                    "American dated exercise expects [maturity] or [start, maturity]".into(),
                ));
            }
            let (t0, tm) = if times.len() == 1 {
                (0.0, times[0])
            } else {
                (times[0], times[1])
            };
            FdExerciseStyle::American {
                start_time: t0,
                maturity: tm,
            }
        } else if times.len() == 1 {
            FdExerciseStyle::European { maturity: times[0] }
        } else {
            FdExerciseStyle::Bermudan {
                exercise_times: times,
            }
        };

        let spec = FdKlugeExtOuSpreadSpec {
            option_type,
            power_weight: 1.0,
            heat_rate,
            strike,
            exercise,
            discount_rate: 0.0,
            power_shape,
            gas_shape,
            t_grid,
            x_grid,
            y_grid,
            u_grid,
            scheme,
        };
        self.price_with_curve(process, &spec, discount_curve)
    }
}

/// Functional entry point returning the scalar NPV from [`FdKlugeExtOuSpreadEngine`].
pub fn price_fd_kluge_ext_ou_spread(
    process: &KlugeExtOuParams,
    spec: &FdKlugeExtOuSpreadSpec,
) -> Result<f64, CommodityError> {
    Ok(FdKlugeExtOuSpreadEngine::new().price(process, spec)?.npv)
}

#[inline]
fn spread_payoff(
    option_type: OptionType,
    power_weight: f64,
    heat_rate: f64,
    strike: f64,
    s_power: f64,
    s_gas: f64,
) -> f64 {
    let basket = power_weight * s_power - heat_rate * s_gas;
    match option_type {
        OptionType::Call => (basket - strike).max(0.0),
        OptionType::Put => (strike - basket).max(0.0),
    }
}

fn extract_maturity(exercise: &FdExerciseStyle) -> Result<f64, CommodityError> {
    match exercise {
        FdExerciseStyle::European { maturity } => {
            if !maturity.is_finite() || *maturity < 0.0 {
                return Err(CommodityError::InvalidInput(
                    "European maturity must be >= 0 and finite".into(),
                ));
            }
            Ok(*maturity)
        }
        FdExerciseStyle::Bermudan { exercise_times } => {
            if exercise_times.is_empty()
                || exercise_times.iter().any(|t| !t.is_finite() || *t < 0.0)
                || exercise_times.windows(2).any(|w| w[1] < w[0])
            {
                return Err(CommodityError::InvalidInput(
                    "Bermudan exercise_times must be non-empty, finite, and sorted >= 0".into(),
                ));
            }
            Ok(*exercise_times.last().unwrap_or(&0.0))
        }
        FdExerciseStyle::American {
            start_time,
            maturity,
        } => {
            if !start_time.is_finite()
                || !maturity.is_finite()
                || *start_time < 0.0
                || *maturity < *start_time
            {
                return Err(CommodityError::InvalidInput(
                    "American requires 0 <= start_time <= maturity".into(),
                ));
            }
            Ok(*maturity)
        }
    }
}

fn validate_shape(shape: Option<&[(f64, f64)]>, name: &str) -> Result<(), CommodityError> {
    if let Some(sh) = shape
        && (sh.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
            || sh.windows(2).any(|w| w[1].0 < w[0].0))
    {
        return Err(CommodityError::InvalidInput(format!(
            "{name} schedule must have sorted finite times and values"
        )));
    }
    Ok(())
}

fn price_kluge_spread_impl(
    process: &KlugeExtOuParams,
    spec: &FdKlugeExtOuSpreadSpec,
    yield_curve: Option<&dyn YieldTermStructure<f64>>,
) -> Result<FdKlugeExtOuSpreadResult, CommodityError> {
    process.validate()?;
    if !spec.power_weight.is_finite()
        || spec.power_weight <= 0.0
        || !spec.heat_rate.is_finite()
        || spec.heat_rate < 0.0
        || !spec.strike.is_finite()
        || !spec.discount_rate.is_finite()
        || spec.t_grid == 0
        || spec.x_grid < 2
        || spec.y_grid < 2
        || spec.u_grid < 2
    {
        return Err(CommodityError::InvalidInput(
            "FdKlugeExtOuSpreadSpec requires finite power_weight > 0, heat_rate >= 0, strike, discount_rate, t_grid >= 1, and spatial grids >= 2".into(),
        ));
    }
    validate_shape(spec.power_shape.as_deref(), "power_shape")?;
    validate_shape(spec.gas_shape.as_deref(), "gas_shape")?;

    let maturity = extract_maturity(&spec.exercise)?;
    let (bermudan_stops, american_start): (Vec<f64>, Option<f64>) = match &spec.exercise {
        FdExerciseStyle::European { .. } => (Vec::new(), None),
        FdExerciseStyle::Bermudan { exercise_times } => (exercise_times.clone(), None),
        FdExerciseStyle::American { start_time, .. } => (
            if *start_time > 0.0 {
                vec![*start_time]
            } else {
                Vec::new()
            },
            Some(*start_time),
        ),
    };

    let fp0 = eval_shape_schedule(spec.power_shape.as_deref(), 0.0);
    let fg0 = eval_shape_schedule(spec.gas_shape.as_deref(), 0.0);
    let sp0 = (fp0 + process.power.x0 + process.power.y0).exp();
    let sg0 = (fg0 + process.gas.u0).exp();
    let immediate_intrinsic = spread_payoff(
        spec.option_type,
        spec.power_weight,
        spec.heat_rate,
        spec.strike,
        sp0,
        sg0,
    );

    if maturity == 0.0 {
        let sign = match spec.option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        let in_money = if immediate_intrinsic > 0.0 { 1.0 } else { 0.0 };
        return Ok(FdKlugeExtOuSpreadResult {
            npv: immediate_intrinsic,
            immediate_intrinsic,
            d_dx0: in_money * sign * spec.power_weight * sp0,
            d_dy0: in_money * sign * spec.power_weight * sp0,
            d_du0: -in_money * sign * spec.heat_rate * sg0,
        });
    }

    let ou_x = process.power.ou_params();
    let x_loc = build_ou_1d_mesher(spec.x_grid, &ou_x, maturity);
    let y_loc = build_exp_jump_1d_mesher(
        spec.y_grid,
        process.power.beta,
        process.power.jump_intensity,
        process.power.eta,
        process.power.y0,
        1e-3,
    );
    let u_loc = build_ou_1d_mesher(spec.u_grid, &process.gas, maturity);

    let nx = x_loc.len();
    let ny = y_loc.len();
    let nu = u_loc.len();
    let slab = nx * ny;

    // Precompute exp(x_loc), exp(y_loc), exp(u_loc) so inner-value evaluation across the 3D mesh
    // uses pure multiplications instead of nx * ny * nu `exp()` calls per step!
    let exp_x: Vec<f64> = x_loc.iter().map(|&x| x.exp()).collect();
    let exp_y: Vec<f64> = y_loc.iter().map(|&y| y.exp()).collect();
    let exp_u: Vec<f64> = u_loc.iter().map(|&u| u.exp()).collect();

    let eval_mesh_payoff = |t: f64, buf: &mut [f64], take_max: bool| {
        let scale_p = eval_shape_schedule(spec.power_shape.as_deref(), t).exp();
        let scale_g = eval_shape_schedule(spec.gas_shape.as_deref(), t).exp();
        for (iu, &eu) in exp_u.iter().enumerate() {
            let g_term = spec.heat_rate * (scale_g * eu);
            let u_off = iu * slab;
            for (iy, &ey) in exp_y.iter().enumerate() {
                let py_scale = spec.power_weight * scale_p * ey;
                let row_off = u_off + iy * nx;
                for (ix, &ex) in exp_x.iter().enumerate() {
                    let basket = py_scale * ex - g_term;
                    let pay = match spec.option_type {
                        OptionType::Call => (basket - spec.strike).max(0.0),
                        OptionType::Put => (spec.strike - basket).max(0.0),
                    };
                    if take_max {
                        if pay > buf[row_off + ix] {
                            buf[row_off + ix] = pay;
                        }
                    } else {
                        buf[row_off + ix] = pay;
                    }
                }
            }
        }
    };

    let mut values = vec![0.0; slab * nu];
    eval_mesh_payoff(maturity, &mut values, false);

    let mut op = KlugeExtOu3dOp::with_curve(
        x_loc.clone(),
        &y_loc,
        u_loc.clone(),
        process,
        spec.discount_rate,
        yield_curve,
    );
    let mut slices = vec![values];

    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.0,
        spec.t_grid,
        &bermudan_stops,
        spec.scheme,
        |sl, t, is_stop| {
            let apply_early = match american_start {
                Some(t_start) => t >= t_start - 1e-12,
                None => is_stop && !bermudan_stops.is_empty(),
            };
            if apply_early {
                eval_mesh_payoff(t, &mut sl[0], true);
            }
        },
    );

    let x0 = process.power.x0;
    let y0 = process.power.y0;
    let u0 = process.gas.u0;
    let grid = &slices[0];
    let npv = interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0, y0, u0);

    let hx = 1e-4_f64;
    let d_dx0 = (interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0 + hx, y0, u0)
        - interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0 - hx, y0, u0))
        / (2.0 * hx);
    let dy_lo = (y0 - hx).max(y_loc[0]);
    let dy_hi = (y0 + hx).min(y_loc[ny - 1]);
    let d_dy0 = if dy_hi > dy_lo + 1e-12 {
        (interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0, dy_hi, u0)
            - interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0, dy_lo, u0))
            / (dy_hi - dy_lo)
    } else {
        0.0
    };
    let d_du0 = (interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0, y0, u0 + hx)
        - interpolate_3d_cubic(&x_loc, &y_loc, &u_loc, grid, x0, y0, u0 - hx))
        / (2.0 * hx);

    Ok(FdKlugeExtOuSpreadResult {
        npv,
        immediate_intrinsic,
        d_dx0,
        d_dy0,
        d_du0,
    })
}
