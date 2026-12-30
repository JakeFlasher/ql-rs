use crate::ast::*;
use ql_ad::Real;
use thiserror::Error;
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum OpCode {
    BeginStep {
        step_idx: usize,
    },
    LoadConst(f64),
    LoadSpot,
    LoadVar(usize),
    StoreVar(usize),
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    SmoothStep(f64),
    Pay {
        discount_time: f64,
    },
    Autocall {
        barrier: f64,
        half_width: f64,
        discount_time: f64,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct BytecodeProgram {
    pub ops: Vec<OpCode>,
    pub times: Vec<f64>,
    pub num_vars: usize,
}

/// Typed validation failure for externally assembled scripted products.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScriptError {
    #[error("invalid bytecode program: {0}")]
    InvalidProgram(String),
}
fn discount_factor<T: Real, const CHECKED: bool>(rate: T, time: f64) -> Result<T, String> {
    let df = (-rate * T::from_f64(time)).exp();
    if CHECKED && (!df.all_lanes_finite() || df.val() <= 0.) {
        return Err("discount factor must be finite and positive".into());
    }
    Ok(df)
}

impl BytecodeProgram {
    pub fn compile(p: &ScriptedProduct) -> Self {
        let mut ops = Vec::with_capacity(p.event_steps.len().saturating_mul(4));
        for (i, e) in p.event_steps.iter().enumerate() {
            ops.push(OpCode::BeginStep { step_idx: i });
            for st in &e.statements {
                compile_stmt(st, &mut ops);
            }
        }
        Self {
            ops,
            times: p.event_steps.iter().map(|x| x.time).collect(),
            num_vars: p.num_vars,
        }
    }

    /// Compile and validate a scripted product before it enters a pricing
    /// service. This is the preferred boundary for externally assembled ASTs.
    pub fn try_compile(p: &ScriptedProduct) -> Result<Self, String> {
        Self::try_compile_typed(p).map_err(|error| error.to_string())
    }

    /// Typed service-facing variant of [`Self::try_compile`].
    pub fn try_compile_typed(p: &ScriptedProduct) -> Result<Self, ScriptError> {
        let program = Self::compile(p);
        program.validate_typed().map(|()| program)
    }

    /// Typed service-facing variant of [`Self::validate`].
    pub fn validate_typed(&self) -> Result<(), ScriptError> {
        self.validate().map_err(ScriptError::InvalidProgram)
    }

    /// Fallible path evaluator for service boundaries.
    ///
    /// Validation is intentionally performed before entering the allocation-
    /// free evaluator, so malformed externally assembled bytecode, short spot
    /// paths, and undersized variable buffers become ordinary errors rather
    /// than VM panics. Repeated inner-loop callers should validate once and use
    /// [`Self::eval_path`] for the compatibility/performance path.
    pub fn try_eval_path<T: Real>(
        &self,
        spots: &[T],
        rate: T,
        vars: &mut [T],
        stack: &mut Vec<T>,
    ) -> Result<T, String> {
        let res = ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if spots.len() < self.times.len() {
                return Err(format!(
                    "path has {} points but program requires {}",
                    spots.len(),
                    self.times.len()
                ));
            }
            if vars.len() < self.num_vars {
                return Err(format!(
                    "variable buffer has {} slots but program requires {}",
                    vars.len(),
                    self.num_vars
                ));
            }
            if !rate.all_lanes_finite()
                || spots
                    .iter()
                    .take(self.times.len())
                    .any(|s| !s.all_lanes_finite())
            {
                return Err("non-finite spot path or rate".into());
            }
            self.eval_path_impl::<T, true>(spots, vars, stack, |_, t| {
                discount_factor::<T, true>(rate, t)
            })
        });
        if res.is_err() {
            stack.clear();
            vars.fill(T::zero());
        }
        res
    }

    /// Validate stack balance, variable bounds, and event-step references before
    /// evaluating externally assembled bytecode. A spot load needs an active step.
    pub fn validate(&self) -> Result<(), String> {
        let mut previous_time = None;
        for (index, &time) in self.times.iter().enumerate() {
            if !time.is_finite() {
                return Err(format!("event time {index} is not finite"));
            }
            if time < 0.0 {
                return Err(format!("event time {index} is negative"));
            }
            if previous_time.is_some_and(|previous| time < previous) {
                return Err(format!(
                    "event time {index} is earlier than its predecessor"
                ));
            }
            previous_time = Some(time);
        }
        let mut depth = 0usize;
        let mut has_step = false;
        for (pc, op) in self.ops.iter().enumerate() {
            let need = |depth: usize, required: usize, opname: &str| {
                if depth < required {
                    Err(format!(
                        "{opname} at pc {pc} needs {required} stack values, found {depth}"
                    ))
                } else {
                    Ok(())
                }
            };
            match *op {
                OpCode::BeginStep { step_idx } => {
                    if step_idx >= self.times.len() {
                        return Err(format!(
                            "BeginStep at pc {pc} references step {step_idx}, but times has length {}",
                            self.times.len()
                        ));
                    }
                    has_step = true;
                }
                OpCode::LoadConst(value) => {
                    if !value.is_finite() {
                        return Err(format!("LoadConst at pc {pc} is not finite"));
                    }
                    depth += 1;
                }
                OpCode::LoadSpot => {
                    if !has_step {
                        return Err(format!("LoadSpot at pc {pc} precedes BeginStep"));
                    }
                    depth += 1;
                }
                OpCode::LoadVar(index) => {
                    if index >= self.num_vars {
                        return Err(format!(
                            "LoadVar at pc {pc} references variable {index}, but num_vars is {}",
                            self.num_vars
                        ));
                    }
                    depth += 1;
                }
                OpCode::StoreVar(index) => {
                    if index >= self.num_vars {
                        return Err(format!(
                            "StoreVar at pc {pc} references variable {index}, but num_vars is {}",
                            self.num_vars
                        ));
                    }
                    need(depth, 1, "StoreVar")?;
                    depth -= 1;
                }
                OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::Div
                | OpCode::Max
                | OpCode::Min => {
                    need(depth, 2, "binary operation")?;
                    depth -= 1;
                }
                OpCode::SmoothStep(width) => {
                    if !width.is_finite() || width < 0.0 {
                        return Err(format!(
                            "SmoothStep at pc {pc} has a non-finite or negative width"
                        ));
                    }
                    need(depth, 2, "SmoothStep")?;
                    depth -= 1;
                }
                OpCode::Pay { discount_time } => {
                    if !discount_time.is_finite() || discount_time < 0.0 {
                        return Err(format!(
                            "Pay at pc {pc} has a non-finite or negative discount time"
                        ));
                    }
                    need(depth, 1, "Pay")?;
                    depth -= 1;
                }
                OpCode::Autocall {
                    barrier,
                    half_width,
                    discount_time,
                } => {
                    if !barrier.is_finite()
                        || !half_width.is_finite()
                        || half_width < 0.0
                        || !discount_time.is_finite()
                        || discount_time < 0.0
                    {
                        return Err(format!(
                            "Autocall at pc {pc} has a non-finite or negative parameter"
                        ));
                    }
                    need(depth, 2, "Autocall")?;
                    depth -= 2;
                }
            }
        }
        if depth != 0 {
            return Err(format!("program leaves {depth} values on the stack"));
        }
        Ok(())
    }

    /// Evaluate one path. Call [`Self::validate`] first for programs assembled
    /// from untrusted or serialized opcodes.
    ///
    /// # Panics
    ///
    /// Panics if the program is malformed, the path is shorter than its event
    /// steps, or the supplied variable/stack buffers violate the program
    /// contract.
    pub fn eval_path<T: Real>(
        &self,
        spots: &[T],
        rate: T,
        vars: &mut [T],
        stack: &mut Vec<T>,
    ) -> T {
        self.eval_path_impl::<T, false>(spots, vars, stack, |_, t| {
            discount_factor::<T, false>(rate, t)
        })
        .expect("unchecked interpreter cannot return an error")
    }

    fn eval_path_impl<T: Real, const CHECKED: bool>(
        &self,
        spots: &[T],
        vars: &mut [T],
        stack: &mut Vec<T>,
        discount: impl Fn(usize, f64) -> Result<T, String>,
    ) -> Result<T, String> {
        vars.fill(T::zero());
        stack.clear();
        let mut pv = T::zero();
        let mut alive = T::one();
        let mut cur = T::zero();
        for (pc, op) in self.ops.iter().enumerate() {
            match *op {
                OpCode::BeginStep { step_idx } => {
                    cur = *spots
                        .get(step_idx)
                        .expect("path is shorter than program times")
                }
                OpCode::LoadConst(x) => stack.push(T::from_f64(x)),
                OpCode::LoadSpot => stack.push(cur),
                OpCode::LoadVar(i) => stack.push(vars[i]),
                OpCode::StoreVar(i) => vars[i] = stack.pop().expect("invalid bytecode stack"),
                OpCode::Add => bin(stack, |a, b| a + b),
                OpCode::Sub => bin(stack, |a, b| a - b),
                OpCode::Mul => bin(stack, |a, b| a * b),
                OpCode::Div => bin(stack, |a, b| a / b),
                OpCode::Max => bin(stack, |a, b| a.max_val(b)),
                OpCode::Min => bin(stack, |a, b| a.min_val(b)),
                OpCode::SmoothStep(w) => {
                    let th = stack.pop().expect("invalid bytecode stack");
                    let x = stack.pop().expect("invalid bytecode stack");
                    stack.push(x.smooth_heaviside(th, w));
                }
                OpCode::Pay { discount_time } => {
                    let a = stack.pop().expect("invalid bytecode stack");
                    let df = discount(pc, discount_time)?;
                    pv += alive * a * df;
                }
                OpCode::Autocall {
                    barrier,
                    half_width,
                    discount_time,
                } => {
                    let red = stack.pop().expect("invalid bytecode stack");
                    let x = stack.pop().expect("invalid bytecode stack");
                    let w = x.smooth_heaviside(T::from_f64(barrier), half_width);
                    let df = discount(pc, discount_time)?;
                    pv += alive * w * red * df;
                    // An exercise probability rounded to one can still
                    // leave a payable survival tail at the next event.
                    alive *= if half_width > 0. && x.val() - barrier > 0.5 * half_width {
                        T::from_f64(barrier).smooth_heaviside(x, half_width)
                    } else {
                        T::one() - w
                    };
                }
            }
            if CHECKED
                && (!pv.all_lanes_finite()
                    || !alive.all_lanes_finite()
                    || stack.last().is_some_and(|x| !x.all_lanes_finite()))
            {
                return Err(format!("non-finite arithmetic at pc {pc}"));
            }
        }
        Ok(pv)
    }
}
fn bin<T: Real, F: Fn(T, T) -> T>(s: &mut Vec<T>, f: F) {
    let b = s.pop().expect("invalid bytecode stack");
    let a = s.pop().expect("invalid bytecode stack");
    s.push(f(a, b));
}
fn compile_expr(e: &Expr, o: &mut Vec<OpCode>) {
    let mut binary = |a: &Expr, b: &Expr, op| {
        compile_expr(a, o);
        compile_expr(b, o);
        o.push(op);
    };
    match e {
        Expr::Const(x) => o.push(OpCode::LoadConst(*x)),
        Expr::Spot => o.push(OpCode::LoadSpot),
        Expr::Var(i) => o.push(OpCode::LoadVar(*i)),
        Expr::Add(a, b) => binary(a, b, OpCode::Add),
        Expr::Sub(a, b) => binary(a, b, OpCode::Sub),
        Expr::Mul(a, b) => binary(a, b, OpCode::Mul),
        Expr::Div(a, b) => binary(a, b, OpCode::Div),
        Expr::Max(a, b) => binary(a, b, OpCode::Max),
        Expr::Min(a, b) => binary(a, b, OpCode::Min),
        Expr::SmoothStep {
            x,
            threshold,
            half_width,
        } => binary(x, threshold, OpCode::SmoothStep(*half_width)),
    }
}
fn compile_stmt(s: &Stmt, o: &mut Vec<OpCode>) {
    match s {
        Stmt::Assign { var, expr } => {
            compile_expr(expr, o);
            o.push(OpCode::StoreVar(*var))
        }
        Stmt::Pay {
            amount,
            discount_time,
        } => {
            compile_expr(amount, o);
            o.push(OpCode::Pay {
                discount_time: *discount_time,
            })
        }
        Stmt::Autocall {
            spot_expr,
            barrier,
            half_width,
            redemption,
            discount_time,
        } => {
            compile_expr(spot_expr, o);
            compile_expr(redemption, o);
            o.push(OpCode::Autocall {
                barrier: *barrier,
                half_width: *half_width,
                discount_time: *discount_time,
            })
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ScriptMcEngine {
    pub n_paths: usize,
    pub seed: u64,
}

#[derive(Clone, Copy)]
enum GbmCarry<'a, T> {
    Flat { rate: T, div: T },
    Curve(&'a dyn Fn(f64) -> T),
}

impl ScriptMcEngine {
    pub fn price_gbm<T: Real>(&self, p: &BytecodeProgram, spot: T, vol: T, rate: T, div: T) -> T {
        self.run_gbm::<T, false>(p, spot, vol, GbmCarry::Flat { rate, div })
            .expect("ScriptMcEngine::price_gbm requires a validated program")
    }

    /// Checked GBM evaluation requires at least one antithetic path pair.
    pub fn try_price_gbm<T: Real>(
        &self,
        p: &BytecodeProgram,
        spot: T,
        vol: T,
        rate: T,
        div: T,
    ) -> Result<T, ScriptError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.run_gbm::<T, true>(p, spot, vol, GbmCarry::Flat { rate, div })
                .map_err(ScriptError::InvalidProgram)
        })
    }

    /// Price with a discount curve and zero dividend yield. Both forms
    /// validate the bytecode. The portfolio engine can skip the numerical
    /// checks when replaying an already checked path on the reverse tape.
    #[doc(hidden)]
    pub fn price_gbm_on_curve<T: Real, const CHECKED: bool>(
        &self,
        p: &BytecodeProgram,
        spot: T,
        vol: T,
        discount: impl Fn(f64) -> T,
    ) -> Result<T, ScriptError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.run_gbm::<T, CHECKED>(p, spot, vol, GbmCarry::Curve(&discount))
                .map_err(ScriptError::InvalidProgram)
        })
    }

    fn run_gbm<T: Real, const CHECKED: bool>(
        &self,
        p: &BytecodeProgram,
        spot: T,
        vol: T,
        carry: GbmCarry<'_, T>,
    ) -> Result<T, String> {
        p.validate()?;
        if CHECKED {
            if self.n_paths == 0 {
                return Err("GBM requires at least one antithetic path pair".into());
            }
            if !spot.all_lanes_finite()
                || !vol.all_lanes_finite()
                || spot.val() <= 0.
                || vol.val() < 0.
                || matches!(carry, GbmCarry::Flat { rate, div } if !rate.all_lanes_finite() || !div.all_lanes_finite())
            {
                return Err(
                    "GBM parameters must be finite with positive spot and non-negative volatility"
                        .into(),
                );
            }
        }
        let discount = |t| {
            let curve = match carry {
                GbmCarry::Flat { rate, .. } => return discount_factor::<T, CHECKED>(rate, t),
                GbmCarry::Curve(f) => f,
            };
            let df = curve(t);
            if CHECKED && (!df.all_lanes_finite() || df.val() <= 0.) {
                return Err("non-finite or non-positive curve discount factor".into());
            }
            Ok(df)
        };
        let rng = ql_mc::PhiloxRng::new(self.seed);
        let n = self.n_paths.max(1);
        let mut mean = ql_mc::sample_moments::AntitheticMean::new(true);
        let mut vars = Vec::new();
        vars.try_reserve_exact(p.num_vars)
            .map_err(|_| "GBM variable buffer is too large".to_owned())?;
        vars.resize(p.num_vars, T::zero());
        let mut stack = Vec::with_capacity(16);
        let mut pos = vec![T::zero(); p.times.len()];
        let mut neg = vec![T::zero(); p.times.len()];
        let mut step_terms = Vec::with_capacity(p.times.len());
        let half = T::from_f64(0.5);
        // Preserve the usual ordering unless the annualized drift overflows.
        // On very short steps the integrated carry and variance can still fit.
        let drift_rate = match carry {
            GbmCarry::Flat { rate, div }
                if (rate.val() - div.val() - 0.5 * vol.val() * vol.val()).is_finite() =>
            {
                Some(rate - div - half * vol * vol)
            }
            _ => None,
        };
        let mut prev = 0.0;
        for &tm in &p.times {
            let dt = tm - prev;
            let vol_sqrt_dt = vol * dt.sqrt();
            let (drift, log_drift) = match carry {
                GbmCarry::Curve(_) => {
                    if dt == 0. {
                        (Some(T::one()), T::zero())
                    } else {
                        let a = discount(prev)?;
                        let b = discount(tm)?;
                        let ratio = a.val() / b.val();
                        let variance = vol.val() * vol.val();
                        if ratio.is_normal()
                            && variance.is_finite()
                            && ratio.ln().abs() + 0.5 * variance * dt <= 700.
                        {
                            let step = (a / b) * (-half * vol * vol * dt).exp();
                            (Some(step), step.ln())
                        } else {
                            (None, a.ln() - b.ln() - half * vol_sqrt_dt * vol_sqrt_dt)
                        }
                    }
                }
                GbmCarry::Flat { rate, div } => {
                    let log = drift_rate.map_or_else(
                        || rate * dt - div * dt - half * vol_sqrt_dt * vol_sqrt_dt,
                        |mu| mu * dt,
                    );
                    ((log.val().abs() <= 700.).then(|| log.exp()), log)
                }
            };
            step_terms.push((drift, log_drift, vol_sqrt_dt));
            prev = tm;
        }

        let mut normals = vec![[0.0; 4]; p.times.len()];
        let mut discounts = vec![T::one(); p.ops.len()];
        for (pc, op) in p.ops.iter().enumerate() {
            discounts[pc] = match *op {
                OpCode::Pay { discount_time } | OpCode::Autocall { discount_time, .. } => {
                    discount(discount_time)?
                }
                _ => T::one(),
            };
        }
        let at_payment = |pc: usize, _| Ok(discounts[pc]);
        for block_start in (0..n).step_by(4) {
            let block = (block_start / 4) as u64;
            let normal_count = (n - block_start).min(4);
            for (j, draws) in normals.iter_mut().enumerate() {
                *draws = rng.normal4(block, j as u32);
            }
            for path in block_start..block_start + normal_count {
                let lane = path - block_start;
                let mut sp = spot;
                let mut sn = spot;
                for (j, &(drift, log_drift, vol_sqrt_dt)) in step_terms.iter().enumerate() {
                    let shock = vol_sqrt_dt * T::from_f64(normals[j][lane]);
                    if let Some(drift) = drift
                        && log_drift.val().abs() + shock.val().abs() <= 700.
                    {
                        // Share one stochastic exponential for the pair.
                        let u = shock.exp();
                        sp *= drift * u;
                        sn *= drift / u;
                    } else {
                        sp = ql_mc::spot_from_log_return(sp, log_drift + shock);
                        sn = ql_mc::spot_from_log_return(sn, log_drift - shock);
                    }
                    if CHECKED
                        && (!sp.all_lanes_finite()
                            || !sn.all_lanes_finite()
                            || sp.val() <= 0.
                            || sn.val() <= 0.)
                    {
                        return Err(format!("invalid GBM spot at step {j}"));
                    }
                    pos[j] = sp;
                    neg[j] = sn;
                }
                let a = p.eval_path_impl::<T, CHECKED>(&pos, &mut vars, &mut stack, at_payment)?;
                let b = p.eval_path_impl::<T, CHECKED>(&neg, &mut vars, &mut stack, at_payment)?;
                mean.push(a);
                mean.push(b);
            }
        }
        let value = if matches!(carry, GbmCarry::Curve(_)) {
            mean.finish()
        } else {
            mean.finish_by(|sum, count| sum / T::from_f64(count))
        }
        .map_err(|_| "GBM requires at least one pair".to_owned())?;
        if CHECKED && !value.all_lanes_finite() {
            return Err("non-finite GBM average".into());
        }
        Ok(value)
    }
}
