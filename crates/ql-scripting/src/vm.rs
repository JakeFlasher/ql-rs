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
            self.eval_path_impl::<T, true>(spots, rate, vars, stack, &[])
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
        self.eval_path_impl::<T, false>(spots, rate, vars, stack, &[])
            .expect("unchecked interpreter cannot return an error")
    }

    fn eval_path_impl<T: Real, const CHECKED: bool>(
        &self,
        spots: &[T],
        rate: T,
        vars: &mut [T],
        stack: &mut Vec<T>,
        discounts: &[T],
    ) -> Result<T, String> {
        vars.fill(T::zero());
        stack.clear();
        let mut pv = T::zero();
        let mut alive = T::one();
        let mut cur = T::zero();
        let discount = |pc: usize, time: f64| {
            discounts
                .get(pc)
                .copied()
                .unwrap_or_else(|| (-rate * T::from_f64(time)).exp())
        };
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
                    let df = discount(pc, discount_time);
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
                    let df = discount(pc, discount_time);
                    pv += alive * w * red * df;
                    alive *= T::one() - w;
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
impl ScriptMcEngine {
    pub fn price_gbm<T: Real>(&self, p: &BytecodeProgram, spot: T, vol: T, rate: T, div: T) -> T {
        p.validate_typed()
            .expect("ScriptMcEngine::price_gbm requires a validated program");
        self.run_gbm::<T, false>(p, spot, vol, rate, div)
            .expect("unchecked GBM cannot return an error")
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
            p.validate_typed()?;
            if self.n_paths == 0 {
                return Err(ScriptError::InvalidProgram(
                    "GBM requires at least one antithetic path pair".into(),
                ));
            }
            if !spot.all_lanes_finite()
                || !vol.all_lanes_finite()
                || !rate.all_lanes_finite()
                || !div.all_lanes_finite()
                || spot.val() <= 0.0
                || vol.val() < 0.0
            {
                return Err(ScriptError::InvalidProgram(
                    "GBM parameters must be finite with positive spot and non-negative volatility"
                        .into(),
                ));
            }
            self.run_gbm::<T, true>(p, spot, vol, rate, div)
                .map_err(ScriptError::InvalidProgram)
        })
    }

    fn run_gbm<T: Real, const CHECKED: bool>(
        &self,
        p: &BytecodeProgram,
        spot: T,
        vol: T,
        rate: T,
        div: T,
    ) -> Result<T, String> {
        let rng = ql_mc::PhiloxRng::new(self.seed);
        let n = self.n_paths.max(1);
        let mut sum = T::zero();
        let mut path_weight = 0.5;
        let mut vars = Vec::new();
        if CHECKED {
            vars.try_reserve_exact(p.num_vars)
                .map_err(|_| "GBM variable buffer is too large".to_owned())?;
        }
        vars.resize(p.num_vars, T::zero());
        let mut stack = Vec::with_capacity(16);
        let mut pos = vec![T::zero(); p.times.len()];
        let mut neg = vec![T::zero(); p.times.len()];
        let mut step_terms = Vec::with_capacity(p.times.len());
        let half = T::from_f64(0.5);
        let drift_rate = rate - div - half * vol * vol;
        let mut prev = 0.0;
        for &tm in &p.times {
            let dt = tm - prev;
            let drift = (drift_rate * dt).exp();
            let vol_sqrt_dt = vol * dt.sqrt();
            step_terms.push((drift, vol_sqrt_dt));
            prev = tm;
        }

        let mut normals = vec![[0.0; 4]; p.times.len()];
        let mut discounts = vec![T::one(); p.ops.len()];
        for (pc, op) in p.ops.iter().enumerate() {
            discounts[pc] = match *op {
                OpCode::Pay { discount_time } | OpCode::Autocall { discount_time, .. } => {
                    (-rate * T::from_f64(discount_time)).exp()
                }
                _ => T::one(),
            };
        }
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
                for (j, &(drift, vol_sqrt_dt)) in step_terms.iter().enumerate() {
                    let z = T::from_f64(normals[j][lane]);
                    let u = (vol_sqrt_dt * z).exp();
                    // Share one stochastic exponential between the two
                    // antithetic paths; the reciprocal preserves exact
                    // sign symmetry and avoids a second transcendental call.
                    sp *= drift * u;
                    sn *= drift / u;
                    pos[j] = sp;
                    neg[j] = sn;
                }
                let a =
                    p.eval_path_impl::<T, CHECKED>(&pos, rate, &mut vars, &mut stack, &discounts)?;
                let b =
                    p.eval_path_impl::<T, CHECKED>(&neg, rate, &mut vars, &mut stack, &discounts)?;
                let pair = a + b;
                let term = if pair.all_lanes_finite() {
                    pair * path_weight
                } else {
                    a * path_weight + b * path_weight
                };
                let next = sum + term;
                if !next.all_lanes_finite() && sum.all_lanes_finite() && term.all_lanes_finite() {
                    // Halve both past and future weights only on overflow.
                    sum = sum * 0.5 + term * 0.5;
                    path_weight *= 0.5;
                } else {
                    sum = next;
                }
            }
        }
        let value = sum / T::from_f64(n as f64 * (2. * path_weight));
        if CHECKED && !value.all_lanes_finite() {
            return Err("non-finite GBM average".into());
        }
        Ok(value)
    }
}
