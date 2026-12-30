//! 3D `(x_power_ou, y_power_spike, u_gas_ou)` Hundsdorfer–Verwer ADI finite-difference PIDE
//! engine for power-vs-gas spark-spread European, Bermudan, and American options
//! (`QuantLib::FdKlugeExtOUSpreadEngine` at `156c70ecb`).

use ql_curves::YieldTermStructure;
use ql_instruments::OptionType;
use ql_time::{Date, DayCounter};

use crate::CommodityError;
use crate::fd_ext_ou_jump::{
    Discount, FdExerciseStyle, FdSchemeConfig, PowerGrid, check_fd_grid, check_spot_moment,
    eval_shape_schedule, extract_maturity, rollback_slices, validate_shape,
};
use crate::power_spike_processes::{KlugeExtOuParams, SpikeLaw, finite};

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

/// Valuation result and initial-state sensitivities at `(x0, y0, u0)` from [`FdKlugeExtOuSpreadEngine`].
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

/// Spark-spread pricing engine (`QuantLib::FdKlugeExtOUSpreadEngine`).
///
/// European exercise integrates the conditional two-asset lognormal law
/// against the exact compound-Poisson shot-noise density (or directly when
/// `jump_intensity == 0`). Bermudan and American exercise use a
/// Hundsdorfer–Verwer ADI PIDE with exact rank-1 reduction when `|rho| == 1`
/// and equal OU reversion speeds. State sensitivities follow the selected
/// exercise branch with shapes fixed. An exercise tie retains continuation,
/// including zero at expiry.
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
        price_kluge_spread_impl(process, spec, None, true)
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
        price_kluge_spread_impl(process, spec, Some(&cr), true)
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
            let t = ql_curves::curve_time(r_clock, ref_date, d);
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
    Ok(price_kluge_spread_impl(process, spec, None, false)?.npv)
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

fn price_kluge_spread_impl(
    process: &KlugeExtOuParams,
    spec: &FdKlugeExtOuSpreadSpec,
    yield_curve: Option<&dyn YieldTermStructure<f64>>,
    risk: bool,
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
    check_fd_grid(
        spec.t_grid,
        spec.x_grid,
        spec.y_grid,
        spec.u_grid,
        if risk { 4 } else { 1 },
        spec.scheme,
    )?;
    validate_shape(spec.power_shape.as_deref(), "power_shape")?;
    validate_shape(spec.gas_shape.as_deref(), "gas_shape")?;

    let maturity = extract_maturity(&spec.exercise)?;
    let (bermudan_stops, american_start): (&[f64], Option<f64>) = match &spec.exercise {
        FdExerciseStyle::European { .. } => (&[], None),
        FdExerciseStyle::Bermudan { exercise_times } => (exercise_times, None),
        FdExerciseStyle::American { start_time, .. } => (
            if *start_time > 0.0 {
                std::slice::from_ref(start_time)
            } else {
                &[]
            },
            Some(*start_time),
        ),
    };

    let fp0 = eval_shape_schedule(spec.power_shape.as_deref(), 0.0);
    let fg0 = eval_shape_schedule(spec.gas_shape.as_deref(), 0.0);
    let sp0 = finite((fp0 + process.power.x0 + process.power.y0).exp())?;
    let sg0 = if spec.heat_rate == 0. {
        0.
    } else {
        finite((fg0 + process.gas.u0).exp())?
    };
    let immediate_intrinsic = spread_payoff(
        spec.option_type,
        spec.power_weight,
        spec.heat_rate,
        spec.strike,
        sp0,
        sg0,
    );

    finite(immediate_intrinsic)?;
    if maturity == 0.0 {
        let sign = match spec.option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        let in_money = if immediate_intrinsic > 0.0 { 1.0 } else { 0.0 };
        let power_delta = finite(in_money * sign * spec.power_weight * sp0)?;
        return Ok(FdKlugeExtOuSpreadResult {
            npv: immediate_intrinsic,
            immediate_intrinsic,
            d_dx0: power_delta,
            d_dy0: power_delta,
            d_du0: finite(-in_money * sign * spec.heat_rate * sg0)?,
        });
    }

    let discount = Discount {
        rate: spec.discount_rate,
        curve: yield_curve,
    };
    if spec.option_type == OptionType::Call {
        check_spot_moment(&process.power, maturity)?;
    }
    let linear = spec.heat_rate == 0. && spec.strike <= 0.;
    if linear && spec.option_type == OptionType::Put {
        return Ok(FdKlugeExtOuSpreadResult {
            npv: 0.,
            immediate_intrinsic,
            d_dx0: 0.,
            d_dy0: 0.,
            d_du0: 0.,
        });
    }
    if spec.exercise.terminal_only(maturity) {
        let df = discount.df(maturity)?;
        if process.power.jump_intensity == 0. || linear {
            return terminal_spread(process, spec, maturity, df, immediate_intrinsic, risk);
        }
        return shot_spread(process, spec, maturity, df, immediate_intrinsic, risk);
    }

    let (mesh, mut op) = PowerGrid::coupled_with_tail_clamp(
        process,
        [spec.x_grid, spec.y_grid, spec.u_grid],
        maturity,
        discount,
        spec.option_type == OptionType::Put,
    );
    let mut slices = vec![vec![0.; mesh.len()]; if risk { 4 } else { 1 }];
    // In centered coordinates the transition kernel is independent of
    // initial levels. Their tangents obey the same rollback as the price.
    let exercise = |sl: &mut [Vec<f64>], t: f64| -> Result<(), CommodityError> {
        let p_shape = eval_shape_schedule(spec.power_shape.as_deref(), t);
        let g_shape = eval_shape_schedule(spec.gas_shape.as_deref(), t);
        let df = mesh.df(t)?;
        let sign = if spec.option_type == OptionType::Call {
            1.
        } else {
            -1.
        };
        let dx = sign * df * (-process.power.alpha * t).exp();
        let dy = sign * df * (-process.power.beta * t).exp();
        let du = -sign * df * (-process.gas.kappa * t).exp();
        mesh.spots(t, p_shape, g_shape, |i, p, g| {
            let power = spec.power_weight * p;
            let gas = if spec.heat_rate == 0. {
                0.
            } else {
                spec.heat_rate * g
            };
            let cash = sign * (power - gas - spec.strike);
            let take = if cash < 0. { 0. } else { df * cash };
            if take > sl[0][i] || !take.is_finite() {
                sl[0][i] = take;
                if risk {
                    sl[1][i] = if cash > 0. { dx * power } else { 0. };
                    sl[2][i] = if cash > 0. { dy * power } else { 0. };
                    sl[3][i] = if cash > 0. { du * gas } else { 0. };
                }
            }
        });
        Ok(())
    };
    exercise(&mut slices, maturity)?;
    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.,
        spec.t_grid,
        bermudan_stops,
        spec.scheme,
        |sl, t, stop| {
            if american_start.map_or(stop, |start| t >= start) {
                exercise(sl, t)?;
            }
            Ok(())
        },
    )?;
    let value = |k: usize| {
        if let Some(v) = slices.get(k) {
            mesh.value(v)
        } else {
            Ok(0.)
        }
    };
    Ok(FdKlugeExtOuSpreadResult {
        npv: value(0)?,
        immediate_intrinsic,
        d_dx0: value(1)?,
        d_dy0: value(2)?,
        d_du0: value(3)?,
    })
}

fn terminal_spread(
    process: &KlugeExtOuParams,
    spec: &FdKlugeExtOuSpreadSpec,
    t: f64,
    df: f64,
    immediate_intrinsic: f64,
    risk: bool,
) -> Result<FdKlugeExtOuSpreadResult, CommodityError> {
    type D = ql_ad::Dual<2>;
    let c = D::from_value;
    let fp = process
        .power
        .forward_price(t, eval_shape_schedule(spec.power_shape.as_deref(), t))?;
    let fg = if spec.heat_rate == 0. {
        1.
    } else {
        process
            .gas
            .forward_price(t, eval_shape_schedule(spec.gas_shape.as_deref(), t))?
    };
    let sx = process.power.ou_params().std_deviation(t);
    let sg = if spec.heat_rate == 0. {
        0.
    } else {
        process.gas.std_deviation(t)
    };
    let rho = process.effective_step_correlation(t);
    let tied = (sx == 0.
        && (sg == 0. || spec.heat_rate == 0.)
        && spec.power_weight * fp - spec.heat_rate * fg == spec.strike)
        || (rho == 1.
            && sx == sg
            && spec.strike == 0.
            && spec.power_weight * fp == spec.heat_rate * fg);
    let means = if risk && !tied {
        [D::variable(fp, 0), D::variable(fg, 1)]
    } else {
        [c(fp), c(fg)]
    };
    let law = ql_vol::TwoAssetLaw {
        means,
        annual_vols: [c(sx), c(sg)],
        weights: [c(spec.power_weight), c(-spec.heat_rate)],
        spread: c(0.),
        expiry: 1.,
        correlation: c(rho),
        model: ql_vol::TwoAssetModel::ShiftedLognormal { shifts: [c(0.); 2] },
    };
    let value = law
        .price(
            c(spec.strike),
            spec.option_type == OptionType::Call,
            false,
            Default::default(),
        )
        .map_err(|why| CommodityError::InvalidInput(why.to_string()))?
        .option_rate
        * df;
    let power = value.d[0] * fp;
    Ok(FdKlugeExtOuSpreadResult {
        npv: finite(value.val)?,
        immediate_intrinsic,
        d_dx0: finite(power * (-process.power.alpha * t).exp())?,
        d_dy0: finite(power * (-process.power.beta * t).exp())?,
        d_du0: finite(value.d[1] * fg * (-process.gas.kappa * t).exp())?,
    })
}

fn shot_spread(
    process: &KlugeExtOuParams,
    spec: &FdKlugeExtOuSpreadSpec,
    t: f64,
    df: f64,
    immediate_intrinsic: f64,
    risk: bool,
) -> Result<FdKlugeExtOuSpreadResult, CommodityError> {
    type D = ql_ad::Dual<2>;
    let c = D::from_value;
    let p = process.power;
    let mut base = p;
    base.jump_intensity = 0.;
    let fp = finite(
        base.forward_price(t, eval_shape_schedule(spec.power_shape.as_deref(), t))?
            * spec.power_weight,
    )?;
    let fg = if spec.heat_rate == 0. {
        0.
    } else {
        finite(
            process
                .gas
                .forward_price(t, eval_shape_schedule(spec.gas_shape.as_deref(), t))?
                * spec.heat_rate,
        )?
    };
    let k = spec.strike;
    let sx = p.ou_params().std_deviation(t);
    let sg = if fg == 0. {
        0.
    } else {
        process.gas.std_deviation(t)
    };
    let rho = process.effective_step_correlation(t);
    let want = spec.option_type == OptionType::Call;
    let ell = if p.eta > 1. {
        p.spike_laplace_log(1., t)?
    } else {
        f64::INFINITY
    };
    let f = if ell > 700. {
        (fp.ln() + ell).exp()
    } else {
        fp * ell.exp()
    };
    let call = f.is_finite() && ell < 700. && f < fg + k;
    let price = |y: f64| -> Result<D, CommodityError> {
        let scale = if call { (ell - y).exp() } else { 1. };
        let cash = if call {
            f
        } else if y > 700. {
            (fp.ln() + y).exp()
        } else {
            fp * y.exp()
        };
        if !cash.is_finite() && !call {
            return Ok(c(0.));
        }
        let gas = fg * scale;
        let strike = k * scale;
        // A zero conditional forward is deterministic. The two-asset law
        // handles these marginals, signed strikes and rank-one exercise ties.
        let law = ql_vol::TwoAssetLaw {
            means: [cash, gas],
            annual_vols: [
                if cash == 0. { 0. } else { sx },
                if gas == 0. { 0. } else { sg },
            ],
            weights: [1., -1.],
            spread: 0.,
            expiry: 1.,
            correlation: rho,
            model: ql_vol::TwoAssetModel::ShiftedLognormal { shifts: [0.; 2] },
        };
        if !risk {
            return law
                .price(strike, call, false, Default::default())
                .map(|p| c(p.option_rate))
                .map_err(|why| CommodityError::InvalidInput(why.to_string()));
        }
        let sign = if call { 1. } else { -1. };
        let (payoff, masses) = law
            .price_with_tilted_probabilities(strike, call, false, Default::default())
            .map_err(|why| CommodityError::InvalidInput(why.to_string()))?;
        Ok(D {
            val: payoff.option_rate,
            d: [cash * sign * masses[0], -gas * sign * masses[1]],
        })
    };

    let mut shot = SpikeLaw::new(&p, t);
    if call {
        // Exponentially tilt the shot law by power so the integrand is bounded.
        shot.tilt_by_power(ell);
    }
    let center = if fg + k > 0. {
        ql_math::scaled_math::log_ratio(fg + k, fp).max(0.)
    } else {
        0.
    };
    let scale_fg = (fg + k).max(fp);
    let rel = if scale_fg > 0. {
        (fg / scale_fg) * sg
    } else {
        sg
    };
    let width = (sx - rho * rel).hypot(rel * ((1. - rho) * (1. + rho)).max(0.).sqrt());
    let mut v = shot.average(price, center, width)?;

    if call != want {
        let sign = if want { 1. } else { -1. };
        v += (D::variable(1., 0) * f - D::variable(1., 1) * fg - c(k)) * sign;
        // On a deterministic tie at the zero-jump atom (P == G + K), both
        // one-sided branches retain continuation (zero derivative), whereas
        // parity adds sign * atom * [fp, -fg].
        let tied_zero = (sx == 0. && (sg == 0. || fg == 0.) && fp == fg + k)
            || (rho == 1. && sx == sg && k == 0. && fp == fg);
        if tied_zero {
            let atom = (-p.jump_intensity * t).exp();
            v.d[0] -= sign * atom * fp;
            v.d[1] += sign * atom * fg;
        }
    }
    v = v * df;
    Ok(FdKlugeExtOuSpreadResult {
        npv: finite(v.val)?,
        immediate_intrinsic,
        d_dx0: finite(v.d[0] * (-p.alpha * t).exp())?,
        d_dy0: finite(v.d[0] * (-p.beta * t).exp())?,
        d_du0: finite(v.d[1] * (-process.gas.kappa * t).exp())?,
    })
}
