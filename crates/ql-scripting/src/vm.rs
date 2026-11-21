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

    /// Validate stack balance, variable bounds, and event-step references.
    ///
    /// `BytecodeProgram` fields remain public for zero-copy construction, so
    /// callers that deserialize or assemble opcodes should call this method
    /// before evaluation.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_string()
    }

    /// Typed service-facing variant of [`Self::validate`].
    pub fn validate_typed(&self) -> Result<(), ScriptError> {
        self.validate_string().map_err(ScriptError::InvalidProgram)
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
        self.validate_string()?;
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
        self.eval_path_impl::<T, true>(spots, rate, vars, stack, &[])
    }

    fn validate_string(&self) -> Result<(), String> {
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
                }
                OpCode::LoadConst(value) => {
                    if !value.is_finite() {
                        return Err(format!("LoadConst at pc {pc} is not finite"));
                    }
                    depth += 1;
                }
                OpCode::LoadSpot => depth += 1,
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
                    if !width.is_finite() {
                        return Err(format!("SmoothStep at pc {pc} has a non-finite width"));
                    }
                    need(depth, 2, "SmoothStep")?;
                    depth -= 1;
                }
                OpCode::Pay { discount_time } => {
                    if !discount_time.is_finite() || discount_time < 0.0 {
                        return Err(format!("Pay at pc {pc} has a non-finite discount time"));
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
                        || !discount_time.is_finite()
                        || discount_time < 0.0
                    {
                        return Err(format!("Autocall at pc {pc} has a non-finite parameter"));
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
        self.eval_path_with_discounts(spots, rate, vars, stack, &[])
    }

    fn eval_path_with_discounts<T: Real>(
        &self,
        spots: &[T],
        rate: T,
        vars: &mut [T],
        stack: &mut Vec<T>,
        discounts: &[T],
    ) -> T {
        self.eval_path_impl::<T, false>(spots, rate, vars, stack, discounts)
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
                    let df = discounts
                        .get(pc)
                        .copied()
                        .unwrap_or_else(|| (-rate * T::from_f64(discount_time)).exp());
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
                    let df = discounts
                        .get(pc)
                        .copied()
                        .unwrap_or_else(|| (-rate * T::from_f64(discount_time)).exp());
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
    match e {
        Expr::Const(x) => o.push(OpCode::LoadConst(*x)),
        Expr::Spot => o.push(OpCode::LoadSpot),
        Expr::Var(i) => o.push(OpCode::LoadVar(*i)),
        Expr::Add(a, b) => {
            compile_expr(a, o);
            compile_expr(b, o);
            o.push(OpCode::Add)
        }
        Expr::Sub(a, b) => {
            compile_expr(a, o);
            compile_expr(b, o);
            o.push(OpCode::Sub)
        }
        Expr::Mul(a, b) => {
            compile_expr(a, o);
            compile_expr(b, o);
            o.push(OpCode::Mul)
        }
        Expr::Div(a, b) => {
            compile_expr(a, o);
            compile_expr(b, o);
            o.push(OpCode::Div)
        }
        Expr::Max(a, b) => {
            compile_expr(a, o);
            compile_expr(b, o);
            o.push(OpCode::Max)
        }
        Expr::Min(a, b) => {
            compile_expr(a, o);
            compile_expr(b, o);
            o.push(OpCode::Min)
        }
        Expr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            compile_expr(x, o);
            compile_expr(threshold, o);
            o.push(OpCode::SmoothStep(*half_width))
        }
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

    /// Checked GBM entry point for externally assembled bytecode.  Validation
    /// is performed once per program, while the inner path evaluator remains
    /// allocation-free and deterministic.
    pub fn try_price_gbm<T: Real>(
        &self,
        p: &BytecodeProgram,
        spot: T,
        vol: T,
        rate: T,
        div: T,
    ) -> Result<T, ScriptError> {
        p.validate_typed()?;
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
        let mut vars = vec![T::zero(); p.num_vars];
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
                sum += (a + b) * half;
            }
        }
        let value = sum / T::from_f64(n as f64);
        if CHECKED && !value.all_lanes_finite() {
            return Err("non-finite GBM average".into());
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::{Dual, Dual2};

    #[test]
    fn checked_gbm_rejects_invalid_parameters() {
        let program = BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![1.0], 100.0, 1.0));
        let engine = ScriptMcEngine {
            n_paths: 1,
            seed: 7,
        };
        let valid = [100.0, 0.2, 0.03, 0.0];
        for index in 0..valid.len() {
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut inputs = valid;
                inputs[index] = invalid;
                let [s, v, r, d] = inputs;
                assert!(engine.try_price_gbm(&program, s, v, r, d).is_err());

                let mut inputs = valid.map(Dual::<1>::from_value);
                inputs[index].d[0] = invalid;
                let [s, v, r, d] = inputs;
                assert!(engine.try_price_gbm(&program, s, v, r, d).is_err());

                let mut inputs = valid.map(Dual2::<1>::from_value);
                inputs[index].d2[0][0] = invalid;
                let [s, v, r, d] = inputs;
                assert!(engine.try_price_gbm(&program, s, v, r, d).is_err());
            }
        }
        for (spot, vol) in [(0.0, 0.2), (-1.0, 0.2), (100.0, -0.1)] {
            assert!(
                engine
                    .try_price_gbm(&program, spot, vol, 0.03, 0.0)
                    .is_err()
            );
        }
    }

    #[test]
    fn unchecked_gbm_runs_linear_payoff_with_non_finite_parameters() {
        let program = BytecodeProgram {
            ops: vec![
                OpCode::BeginStep { step_idx: 0 },
                OpCode::LoadSpot,
                OpCode::Pay { discount_time: 1.0 },
            ],
            times: vec![1.0],
            num_vars: 0,
        };
        let engine = ScriptMcEngine {
            n_paths: 1,
            seed: 7,
        };
        let valid = [100.0, 0.2, 0.03, 0.0];
        for index in 0..valid.len() {
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut inputs = valid;
                inputs[index] = invalid;
                let [s, v, r, d] = inputs;
                let price = engine.price_gbm(&program, s, v, r, d);
                if invalid.is_nan() {
                    assert!(price.is_nan());
                }

                let mut inputs = valid.map(Dual::<1>::from_value);
                inputs[index].d[0] = invalid;
                let [s, v, r, d] = inputs;
                let price = engine.price_gbm(&program, s, v, r, d);
                assert!(price.val.is_finite());
                assert!(!price.d[0].is_finite());

                let mut inputs = valid.map(Dual2::<1>::from_value);
                inputs[index].d2[0][0] = invalid;
                let [s, v, r, d] = inputs;
                let price = engine.price_gbm(&program, s, v, r, d);
                assert!(price.val.is_finite());
                assert!(!price.d2[0][0].is_finite());
            }
        }
    }

    #[test]
    fn unchecked_gbm_preserves_asian_call_nan_floor() {
        let program =
            BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![0.5, 1.0], 100.0, 1.0));
        let engine = ScriptMcEngine {
            n_paths: 1,
            seed: 7,
        };
        assert_eq!(engine.price_gbm(&program, 100.0, f64::NAN, 0.03, 0.0), 0.0);
    }

    #[test]
    #[should_panic(expected = "ScriptMcEngine::price_gbm requires a validated program")]
    fn invalid_bytecode_is_not_hidden_by_nan_parameters() {
        let program = BytecodeProgram {
            ops: vec![OpCode::Add],
            times: vec![1.0],
            num_vars: 0,
        };
        ScriptMcEngine {
            n_paths: 1,
            seed: 7,
        }
        .price_gbm(&program, f64::NAN, 0.2, 0.03, 0.0);
    }
}
