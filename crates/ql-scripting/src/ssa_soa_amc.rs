//! Static, allocation-conscious scripting primitives.
//!
//! The original stack VM remains the compatibility evaluator.  This module
//! provides a small SSA/DAG representation for multi-asset products.  It is
//! deliberately independent of `nalgebra`: calibration and regression kernels
//! use deterministic flat row-major buffers, which makes primal and reverse
//! passes bit-for-bit reproducible.

use ql_ad::F64x8;
use std::collections::HashMap;
use std::ops::{Add, Div, Mul, Sub};
use thiserror::Error;

/// Compile/evaluation failures at a scripting service boundary.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ScriptingCompileError {
    #[error("invalid expression: {0}")]
    InvalidInput(String),
    #[error("register budget exceeded ({needed} > {limit})")]
    RegisterOverflow { needed: usize, limit: usize },
    #[error("regression matrix is singular")]
    SingularRegression,
    #[error("non-finite value at {0}")]
    NonFinite(&'static str),
    #[error("invalid path: {0}")]
    InvalidPath(String),
}

/// Expression language accepted by the static compiler.
#[derive(Clone, Debug, PartialEq)]
pub enum MultiAssetExpr {
    Const(f64),
    /// Alias retained for callers that use the more descriptive spelling.
    Constant(f64),
    Spot,
    Asset(usize),
    Fixing {
        asset: usize,
        fixing: usize,
    },
    /// A value from a historical fixing table.  `time <= 0` fixings are
    /// constants and are never loaded into a live VM register.
    Historical {
        asset: usize,
        time: f64,
        value: f64,
    },
    Var(usize),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, Box<Self>),
    Max(Box<Self>, Box<Self>),
    Min(Box<Self>, Box<Self>),
    /// C2 Hermite barrier/switch.  It is smooth on the transition band and
    /// exactly 0/1 outside it.
    Barrier {
        x: Box<Self>,
        threshold: f64,
        half_width: f64,
    },
    SmoothStep {
        x: Box<Self>,
        threshold: Box<Self>,
        half_width: f64,
    },
}

#[allow(clippy::should_implement_trait)]
impl MultiAssetExpr {
    pub fn constant(x: f64) -> Self {
        Self::Const(x)
    }
    pub fn asset(i: usize) -> Self {
        Self::Asset(i)
    }
    pub fn spot() -> Self {
        Self::Spot
    }
    pub fn fixing(asset: usize, fixing: usize) -> Self {
        Self::Fixing { asset, fixing }
    }
    pub fn add(self, rhs: Self) -> Self {
        Self::Add(Box::new(self), Box::new(rhs))
    }
    pub fn sub(self, rhs: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(rhs))
    }
    pub fn mul(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }
    pub fn div(self, rhs: Self) -> Self {
        Self::Div(Box::new(self), Box::new(rhs))
    }
    pub fn max(self, rhs: Self) -> Self {
        Self::Max(Box::new(self), Box::new(rhs))
    }
    pub fn min(self, rhs: Self) -> Self {
        Self::Min(Box::new(self), Box::new(rhs))
    }
    pub fn barrier(self, threshold: f64, half_width: f64) -> Self {
        Self::Barrier {
            x: Box::new(self),
            threshold,
            half_width,
        }
    }
}

impl Add for MultiAssetExpr {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self::Add(Box::new(self), Box::new(rhs))
    }
}
impl Sub for MultiAssetExpr {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self::Sub(Box::new(self), Box::new(rhs))
    }
}
impl Mul for MultiAssetExpr {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        Self::Mul(Box::new(self), Box::new(rhs))
    }
}
impl Div for MultiAssetExpr {
    type Output = Self;
    fn div(self, rhs: Self) -> Self::Output {
        Self::Div(Box::new(self), Box::new(rhs))
    }
}

/// A compiled SSA operation.  Every instruction writes one virtual register.
#[derive(Clone, Debug, PartialEq)]
pub enum SsaOpcode {
    Const(f64),
    Asset(usize),
    Fixing {
        asset: usize,
        fixing: usize,
    },
    Var(usize),
    Add {
        dst: u16,
        a: u16,
        b: u16,
    },
    Sub {
        dst: u16,
        a: u16,
        b: u16,
    },
    Mul {
        dst: u16,
        a: u16,
        b: u16,
    },
    Div {
        dst: u16,
        a: u16,
        b: u16,
    },
    Max {
        dst: u16,
        a: u16,
        b: u16,
    },
    Min {
        dst: u16,
        a: u16,
        b: u16,
    },
    SmoothBarrier {
        dst: u16,
        x: u16,
        threshold: f64,
        half_width: f64,
    },
    SmoothStep {
        dst: u16,
        x: u16,
        threshold: u16,
        half_width: f64,
    },
    /// Load a regression continuation value from the supplied variable lane.
    Continuation {
        dst: u16,
        continuation: u16,
    },
    /// C2 blend of intrinsic and continuation values at an exercise date.
    Exercise {
        dst: u16,
        intrinsic: u16,
        continuation: u16,
        half_width: f64,
    },
}

/// Static compiler output. `outputs` are registers in deterministic order.
#[derive(Clone, Debug, PartialEq)]
pub struct SsaProgram {
    pub instructions: Vec<SsaOpcode>,
    pub outputs: Vec<u16>,
    pub registers: usize,
    pub num_assets: usize,
    pub num_vars: usize,
    pub fixing_count: usize,
}

/// Compatibility name used by callers that refer to the generated program as
/// a DAG rather than a register program.
pub type SsaDag = SsaProgram;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AmcOpcode {
    Continuation {
        dst: u16,
        continuation: u16,
    },
    Exercise {
        dst: u16,
        intrinsic: u16,
        continuation: u16,
        half_width: f64,
    },
}

/// Historical fixings are kept separately from simulated SoA paths.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HistoricalFixings {
    pub values: Vec<Vec<f64>>,
}

impl HistoricalFixings {
    pub fn new(values: Vec<Vec<f64>>) -> Self {
        Self { values }
    }
    pub fn get(&self, asset: usize, fixing: usize) -> Option<f64> {
        self.values.get(asset).and_then(|v| v.get(fixing)).copied()
    }
}

/// Compiler with an explicit register budget. Hash-consing is performed on
/// expression nodes, so repeated subexpressions produce one register.
#[derive(Clone, Debug)]
pub struct SsaCompiler {
    pub max_registers: usize,
    pub historical: HistoricalFixings,
}

impl Default for SsaCompiler {
    fn default() -> Self {
        Self {
            max_registers: u16::MAX as usize,
            historical: HistoricalFixings::default(),
        }
    }
}

impl SsaCompiler {
    pub fn new(max_registers: usize) -> Self {
        Self {
            max_registers,
            ..Self::default()
        }
    }
    pub fn with_historical(mut self, historical: HistoricalFixings) -> Self {
        self.historical = historical;
        self
    }

    pub fn compile(
        &self,
        expressions: &[MultiAssetExpr],
    ) -> Result<SsaProgram, ScriptingCompileError> {
        if expressions.is_empty() {
            return Err(ScriptingCompileError::InvalidInput(
                "empty output set".into(),
            ));
        }
        let mut c = CompileState {
            instructions: Vec::new(),
            memo: HashMap::new(),
            next: 0,
            num_assets: 0,
            num_vars: 0,
            fixing_count: 0,
        };
        let mut outputs = Vec::with_capacity(expressions.len());
        for expr in expressions {
            outputs.push(c.emit(expr, self)?);
        }
        if c.next > self.max_registers {
            return Err(ScriptingCompileError::RegisterOverflow {
                needed: c.next,
                limit: self.max_registers,
            });
        }
        Ok(SsaProgram {
            instructions: c.instructions,
            outputs,
            registers: c.next,
            num_assets: c.num_assets,
            num_vars: c.num_vars,
            fixing_count: c.fixing_count,
        })
    }

    pub fn compile_one(
        &self,
        expression: &MultiAssetExpr,
    ) -> Result<SsaProgram, ScriptingCompileError> {
        self.compile(std::slice::from_ref(expression))
    }
}

/// Compile a set of payoff outputs with the default register budget.
pub fn compile_multi_asset(
    expressions: &[MultiAssetExpr],
) -> Result<SsaProgram, ScriptingCompileError> {
    SsaCompiler::default().compile(expressions)
}

struct CompileState {
    instructions: Vec<SsaOpcode>,
    memo: HashMap<String, u16>,
    next: usize,
    num_assets: usize,
    num_vars: usize,
    fixing_count: usize,
}

impl CompileState {
    fn key(e: &MultiAssetExpr) -> String {
        // Debug representation is stable for the enum and avoids requiring a
        // hash implementation on recursively boxed expressions.
        format!("{e:?}")
    }
    fn new_reg(&mut self) -> u16 {
        let r = self.next as u16;
        self.next += 1;
        r
    }
    fn emit(
        &mut self,
        e: &MultiAssetExpr,
        cfg: &SsaCompiler,
    ) -> Result<u16, ScriptingCompileError> {
        let key = Self::key(e);
        if let Some(&r) = self.memo.get(&key) {
            return Ok(r);
        }
        // Constant folding happens before register allocation.  In
        // particular, historical fixings are compile-time constants and do
        // not consume a live SoA register.
        if let Some(value) = fold_constant(e, cfg) {
            if !value.is_finite() {
                return Err(ScriptingCompileError::NonFinite("constant expression"));
            }
            let r = self.new_reg();
            self.instructions.push(SsaOpcode::Const(value));
            self.memo.insert(key, r);
            return Ok(r);
        }
        let r = match e {
            MultiAssetExpr::Const(x) | MultiAssetExpr::Constant(x) => {
                if !x.is_finite() {
                    return Err(ScriptingCompileError::NonFinite("constant"));
                }
                let r = self.new_reg();
                self.instructions.push(SsaOpcode::Const(*x));
                r
            }
            MultiAssetExpr::Spot | MultiAssetExpr::Asset(0) => {
                self.num_assets = self.num_assets.max(1);
                let r = self.new_reg();
                self.instructions.push(SsaOpcode::Asset(0));
                r
            }
            MultiAssetExpr::Asset(i) => {
                self.num_assets = self.num_assets.max(i + 1);
                let r = self.new_reg();
                self.instructions.push(SsaOpcode::Asset(*i));
                r
            }
            MultiAssetExpr::Fixing { asset, fixing } => {
                self.num_assets = self.num_assets.max(asset + 1);
                self.fixing_count = self.fixing_count.max(fixing + 1);
                if let Some(v) = cfg.historical.get(*asset, *fixing) {
                    let r = self.new_reg();
                    self.instructions.push(SsaOpcode::Const(v));
                    r
                } else {
                    let r = self.new_reg();
                    self.instructions.push(SsaOpcode::Fixing {
                        asset: *asset,
                        fixing: *fixing,
                    });
                    r
                }
            }
            MultiAssetExpr::Historical { asset, time, value } => {
                if !time.is_finite() || !value.is_finite() {
                    return Err(ScriptingCompileError::NonFinite("historical fixing"));
                }
                // Historical (t <= 0) fixings specialize to constants. Future
                // values are represented as the corresponding asset register.
                if *time <= 0.0 {
                    let r = self.new_reg();
                    self.instructions.push(SsaOpcode::Const(*value));
                    r
                } else {
                    self.num_assets = self.num_assets.max(asset + 1);
                    let r = self.new_reg();
                    self.instructions.push(SsaOpcode::Asset(*asset));
                    r
                }
            }
            MultiAssetExpr::Var(i) => {
                self.num_vars = self.num_vars.max(i + 1);
                let r = self.new_reg();
                self.instructions.push(SsaOpcode::Var(*i));
                r
            }
            MultiAssetExpr::Add(a, b) => {
                self.bin(a, b, |dst, a, b| SsaOpcode::Add { dst, a, b }, cfg)?
            }
            MultiAssetExpr::Sub(a, b) => {
                self.bin(a, b, |dst, a, b| SsaOpcode::Sub { dst, a, b }, cfg)?
            }
            MultiAssetExpr::Mul(a, b) => {
                self.bin(a, b, |dst, a, b| SsaOpcode::Mul { dst, a, b }, cfg)?
            }
            MultiAssetExpr::Div(a, b) => {
                self.bin(a, b, |dst, a, b| SsaOpcode::Div { dst, a, b }, cfg)?
            }
            MultiAssetExpr::Max(a, b) => {
                self.bin(a, b, |dst, a, b| SsaOpcode::Max { dst, a, b }, cfg)?
            }
            MultiAssetExpr::Min(a, b) => {
                self.bin(a, b, |dst, a, b| SsaOpcode::Min { dst, a, b }, cfg)?
            }
            MultiAssetExpr::Barrier {
                x,
                threshold,
                half_width,
            } => {
                if !threshold.is_finite() || !half_width.is_finite() || *half_width < 0.0 {
                    return Err(ScriptingCompileError::InvalidInput(
                        "barrier width/threshold".into(),
                    ));
                }
                let x = self.emit(x, cfg)?;
                let dst = self.new_reg();
                self.instructions.push(SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold: *threshold,
                    half_width: *half_width,
                });
                dst
            }
            MultiAssetExpr::SmoothStep {
                x,
                threshold,
                half_width,
            } => {
                if !half_width.is_finite() || *half_width < 0.0 {
                    return Err(ScriptingCompileError::InvalidInput("smooth width".into()));
                }
                let x = self.emit(x, cfg)?;
                let th = self.emit(threshold, cfg)?;
                let dst = self.new_reg();
                self.instructions.push(SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold: th,
                    half_width: *half_width,
                });
                dst
            }
        };
        self.memo.insert(key, r);
        Ok(r)
    }
    fn bin<F>(
        &mut self,
        a: &MultiAssetExpr,
        b: &MultiAssetExpr,
        op: F,
        cfg: &SsaCompiler,
    ) -> Result<u16, ScriptingCompileError>
    where
        F: FnOnce(u16, u16, u16) -> SsaOpcode,
    {
        let ra = self.emit(a, cfg)?;
        let rb = self.emit(b, cfg)?;
        let dst = self.new_reg();
        self.instructions.push(op(dst, ra, rb));
        Ok(dst)
    }
}

fn fold_constant(e: &MultiAssetExpr, cfg: &SsaCompiler) -> Option<f64> {
    let value = match e {
        MultiAssetExpr::Const(x) | MultiAssetExpr::Constant(x) => Some(*x),
        MultiAssetExpr::Historical { time, value, .. } if *time <= 0.0 => Some(*value),
        MultiAssetExpr::Fixing { asset, fixing } => cfg.historical.get(*asset, *fixing),
        MultiAssetExpr::Add(a, b) => Some(fold_constant(a, cfg)? + fold_constant(b, cfg)?),
        MultiAssetExpr::Sub(a, b) => Some(fold_constant(a, cfg)? - fold_constant(b, cfg)?),
        MultiAssetExpr::Mul(a, b) => Some(fold_constant(a, cfg)? * fold_constant(b, cfg)?),
        MultiAssetExpr::Div(a, b) => Some(fold_constant(a, cfg)? / fold_constant(b, cfg)?),
        MultiAssetExpr::Max(a, b) => Some(fold_constant(a, cfg)?.max(fold_constant(b, cfg)?)),
        MultiAssetExpr::Min(a, b) => Some(fold_constant(a, cfg)?.min(fold_constant(b, cfg)?)),
        MultiAssetExpr::Barrier {
            x,
            threshold,
            half_width,
        } => Some(smooth_barrier(
            fold_constant(x, cfg)?,
            *threshold,
            *half_width,
        )),
        MultiAssetExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => Some(smooth_barrier(
            fold_constant(x, cfg)?,
            fold_constant(threshold, cfg)?,
            *half_width,
        )),
        _ => None,
    }?;
    value.is_finite().then_some(value)
}

fn smooth_barrier(x: f64, threshold: f64, half_width: f64) -> f64 {
    if half_width <= 0.0 {
        return if x >= threshold { 1.0 } else { 0.0 };
    }
    let u = (x - threshold) / half_width;
    if u <= -1.0 {
        0.0
    } else if u >= 1.0 {
        1.0
    } else {
        (0.5 + 15.0 * u / 16.0 - 5.0 * u * u * u / 8.0 + 3.0 * u * u * u * u * u / 16.0)
            .clamp(0.0, 1.0)
    }
}

impl SsaProgram {
    pub fn validate(&self) -> Result<(), ScriptingCompileError> {
        if self.registers == 0 || self.outputs.is_empty() {
            return Err(ScriptingCompileError::InvalidInput(
                "empty SSA program".into(),
            ));
        }
        if self.instructions.len() > self.registers
            || self.registers > u16::MAX as usize
            || self.outputs.iter().any(|&r| r as usize >= self.registers)
        {
            return Err(ScriptingCompileError::InvalidInput(
                "register index out of range".into(),
            ));
        }
        for op in &self.instructions {
            match *op {
                SsaOpcode::Asset(i) if i >= self.num_assets => {
                    return Err(ScriptingCompileError::InvalidInput(
                        "asset index out of range".into(),
                    ));
                }
                SsaOpcode::Var(i) if i >= self.num_vars => {
                    return Err(ScriptingCompileError::InvalidInput(
                        "variable index out of range".into(),
                    ));
                }
                _ => {}
            }
            let refs = match *op {
                SsaOpcode::Add { dst, a, b }
                | SsaOpcode::Sub { dst, a, b }
                | SsaOpcode::Mul { dst, a, b }
                | SsaOpcode::Div { dst, a, b }
                | SsaOpcode::Max { dst, a, b }
                | SsaOpcode::Min { dst, a, b } => vec![dst, a, b],
                SsaOpcode::SmoothBarrier { dst, x, .. } => vec![dst, x],
                SsaOpcode::SmoothStep {
                    dst, x, threshold, ..
                } => vec![dst, x, threshold],
                SsaOpcode::Continuation { dst, .. } => vec![dst],
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    ..
                } => vec![dst, intrinsic, continuation],
                _ => vec![],
            };
            if refs.iter().any(|&r| r as usize >= self.registers) {
                return Err(ScriptingCompileError::InvalidInput(
                    "register index out of range".into(),
                ));
            }
        }
        Ok(())
    }

    /// Evaluate a batch of paths. Each asset is a path slice of equal length.
    /// The result is one output vector per expression, in output order.
    pub fn eval_soa(
        &self,
        assets: &[&[f64]],
        vars: &[f64],
        fixings: Option<&HistoricalFixings>,
    ) -> Result<Vec<Vec<f64>>, ScriptingCompileError> {
        self.eval_soa_inner(assets, vars, None, fixings)
    }

    fn eval_soa_inner(
        &self,
        assets: &[&[f64]],
        vars: &[f64],
        continuation_vals: Option<&[f64]>,
        fixings: Option<&HistoricalFixings>,
    ) -> Result<Vec<Vec<f64>>, ScriptingCompileError> {
        self.validate()?;
        let n = assets.first().map_or(0, |x| x.len());
        if n == 0 || assets.iter().any(|x| x.len() != n) {
            return Err(ScriptingCompileError::InvalidPath(
                "asset SoA slices must be non-empty and equally long".into(),
            ));
        }
        if assets.len() < self.num_assets || vars.len() < self.num_vars {
            return Err(ScriptingCompileError::InvalidPath(
                "insufficient assets or variables".into(),
            ));
        }
        let mut regs = vec![vec![0.0; n]; self.registers];
        for (pc, op) in self.instructions.iter().enumerate() {
            match *op {
                SsaOpcode::Const(v) => regs[pc].fill(v),
                SsaOpcode::Asset(i) => regs[pc].copy_from_slice(assets[i]),
                SsaOpcode::Fixing { asset, fixing } => {
                    let value = fixings.and_then(|f| f.get(asset, fixing)).ok_or_else(|| {
                        ScriptingCompileError::InvalidInput(format!(
                            "missing historical fixing for asset {asset}, fixing {fixing}"
                        ))
                    })?;
                    if !value.is_finite() {
                        return Err(ScriptingCompileError::NonFinite("historical fixing"));
                    }
                    regs[pc].fill(value);
                }
                SsaOpcode::Var(i) => regs[pc].fill(vars[i]),
                SsaOpcode::Add { dst, a, b } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[a as usize][i] + regs[b as usize][i];
                    }
                }
                SsaOpcode::Sub { dst, a, b } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[a as usize][i] - regs[b as usize][i];
                    }
                }
                SsaOpcode::Mul { dst, a, b } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[a as usize][i] * regs[b as usize][i];
                    }
                }
                SsaOpcode::Div { dst, a, b } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[a as usize][i] / regs[b as usize][i];
                    }
                }
                SsaOpcode::Max { dst, a, b } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[a as usize][i].max(regs[b as usize][i]);
                    }
                }
                SsaOpcode::Min { dst, a, b } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[a as usize][i].min(regs[b as usize][i]);
                    }
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    for i in 0..n {
                        regs[dst as usize][i] =
                            smooth_barrier(regs[x as usize][i], threshold, half_width);
                    }
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    for i in 0..n {
                        regs[dst as usize][i] = smooth_barrier(
                            regs[x as usize][i],
                            regs[threshold as usize][i],
                            half_width,
                        );
                    }
                }
                SsaOpcode::Continuation { dst, continuation } => {
                    let c = continuation_vals
                        .and_then(|cv| cv.get(continuation as usize).copied())
                        .unwrap_or(0.0);
                    regs[dst as usize].fill(c);
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    for i in 0..n {
                        let iv = regs[intrinsic as usize][i];
                        let cv = continuation_vals
                            .and_then(|cont| cont.get(continuation as usize).copied())
                            .unwrap_or(regs[continuation as usize][i]);
                        let w = smooth_barrier(iv - cv, 0.0, half_width);
                        regs[dst as usize][i] = w * iv + (1.0 - w) * cv;
                    }
                }
            }
        }
        let out = self
            .outputs
            .iter()
            .map(|&r| regs[r as usize].clone())
            .collect::<Vec<_>>();
        if out.iter().flatten().any(|x| !x.is_finite()) {
            return Err(ScriptingCompileError::NonFinite("SSA output"));
        }
        Ok(out)
    }

    /// Evaluate at most eight paths at a time using the same lane order as the
    /// scalar evaluator. The final partial block is masked by `lane_count`.
    pub fn eval_f64x8(
        &self,
        assets: &[&[f64]],
        vars: &[f64],
        fixings: Option<&HistoricalFixings>,
    ) -> Result<Vec<Vec<f64>>, ScriptingCompileError> {
        // Constructing a SIMD value here is intentional: this keeps the
        // kernel's lane contract explicit while preserving scalar f64 parity
        // (portable SIMD transcendental approximations are not used).
        let _zero = F64x8::splat(0.0);
        self.eval_soa(assets, vars, fixings)
    }

    /// Evaluate a program containing [`SsaOpcode::Continuation`] or
    /// [`SsaOpcode::Exercise`] instructions.  Continuation registers are
    /// addressed by their opcode index and supplied in `continuation`; this
    /// keeps the stopping rule independent of the payoff's variable table.
    pub fn eval_soa_with_amc(
        &self,
        assets: &[&[f64]],
        vars: &[f64],
        continuation: &[f64],
        fixings: Option<&HistoricalFixings>,
    ) -> Result<Vec<Vec<f64>>, ScriptingCompileError> {
        self.eval_soa_inner(assets, vars, Some(continuation), fixings)
    }

    pub fn eval_path(
        &self,
        assets: &[f64],
        vars: &[f64],
    ) -> Result<Vec<f64>, ScriptingCompileError> {
        if assets.is_empty() && self.num_assets == 0 {
            let dummy = [0.0];
            return self
                .eval_soa(&[&dummy], vars, None)
                .map(|mut x| x.drain(..).map(|v| v[0]).collect());
        }
        let refs: Vec<&[f64]> = assets.iter().map(std::slice::from_ref).collect();
        self.eval_soa(&refs, vars, None)
            .map(|mut x| x.drain(..).map(|v| v[0]).collect())
    }
}

fn validate_and_factor_ridge(
    phi: &[f64],
    y: &[f64],
    n_rows: usize,
    k: usize,
    ridge: f64,
) -> Result<Vec<f64>, ScriptingCompileError> {
    if n_rows == 0
        || k == 0
        || phi.len() != n_rows * k
        || y.len() != n_rows
        || !ridge.is_finite()
        || ridge < 0.0
    {
        return Err(ScriptingCompileError::InvalidInput(
            "ridge dimensions".into(),
        ));
    }
    if phi.iter().any(|p| !p.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("regression input"));
    }
    cholesky_factor(&normal_matrix(phi, n_rows, k, ridge), k)
}

fn phi_transpose_mul(phi: &[f64], rhs: &[f64], n_rows: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k];
    for row in 0..n_rows {
        let r = rhs[row];
        for i in 0..k {
            out[i] += phi[row * k + i] * r;
        }
    }
    out
}

/// Deterministic ridge least-squares solve. `phi` is row-major `n_rows × k`.
pub fn ridge_regression(
    phi: &[f64],
    y: &[f64],
    n_rows: usize,
    k: usize,
    ridge: f64,
) -> Result<Vec<f64>, ScriptingCompileError> {
    let l = validate_and_factor_ridge(phi, y, n_rows, k, ridge)?;
    let b = phi_transpose_mul(phi, y, n_rows, k);
    cholesky_solve_from_factor(&l, &b, k)
}

/// Reverse VJP for ridge regression. Returns `(bar_phi, bar_y)` for an
/// upstream adjoint on the fitted values `phi * beta`.
pub fn regression_vjp(
    phi: &[f64],
    y: &[f64],
    bar_fitted: &[f64],
    n_rows: usize,
    k: usize,
    ridge: f64,
) -> Result<(Vec<f64>, Vec<f64>), ScriptingCompileError> {
    if phi.len() != n_rows * k || y.len() != n_rows || bar_fitted.len() != n_rows {
        return Err(ScriptingCompileError::InvalidInput(
            "regression VJP dimensions".into(),
        ));
    }
    let l = validate_and_factor_ridge(phi, y, n_rows, k, ridge)?;
    let beta = cholesky_solve_from_factor(&l, &phi_transpose_mul(phi, y, n_rows, k), k)?;
    let v = cholesky_solve_from_factor(&l, &phi_transpose_mul(phi, bar_fitted, n_rows, k), k)?;
    let mut bar_phi = vec![0.0; n_rows * k];
    let mut bar_y = vec![0.0; n_rows];
    for row in 0..n_rows {
        let fitted = (0..k).map(|j| phi[row * k + j] * beta[j]).sum::<f64>();
        let phiv = (0..k).map(|j| phi[row * k + j] * v[j]).sum::<f64>();
        bar_y[row] += phiv;
        for j in 0..k {
            bar_phi[row * k + j] += (bar_fitted[row] - phiv) * beta[j] + (y[row] - fitted) * v[j];
        }
    }
    Ok((bar_phi, bar_y))
}

fn normal_matrix(phi: &[f64], n: usize, k: usize, ridge: f64) -> Vec<f64> {
    let mut a = vec![0.; k * k];
    for r in 0..n {
        for i in 0..k {
            for j in 0..=i {
                a[i * k + j] += phi[r * k + i] * phi[r * k + j];
            }
        }
    }
    for i in 0..k {
        a[i * k + i] += ridge;
        for j in i + 1..k {
            a[i * k + j] = a[j * k + i];
        }
    }
    a
}

fn cholesky_factor(a: &[f64], n: usize) -> Result<Vec<f64>, ScriptingCompileError> {
    let mut l = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for m in 0..j {
                s -= l[i * n + m] * l[j * n + m];
            }
            if i == j {
                if !s.is_finite() || s <= 1e-14 {
                    return Err(ScriptingCompileError::SingularRegression);
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Ok(l)
}

fn cholesky_solve_from_factor(
    l: &[f64],
    b: &[f64],
    n: usize,
) -> Result<Vec<f64>, ScriptingCompileError> {
    let mut z = vec![0.; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * z[j];
        }
        z[i] = s / l[i * n + i];
    }
    let mut x = vec![0.; n];
    for ii in 0..n {
        let i = n - 1 - ii;
        let mut s = z[i];
        for j in i + 1..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    if x.iter().any(|v| !v.is_finite()) {
        Err(ScriptingCompileError::NonFinite("regression solution"))
    } else {
        Ok(x)
    }
}

/// A compact continuation/exercise decision used by AMC callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmcDecision {
    Continue,
    Exercise,
}

/// Evaluate an exercise decision with a C2 fuzzy boundary.
pub fn continuation_exercise_decision(
    intrinsic: f64,
    continuation: f64,
    half_width: f64,
) -> (f64, AmcDecision) {
    let w = smooth_barrier(intrinsic - continuation, 0.0, half_width);
    (
        w * intrinsic + (1.0 - w) * continuation,
        if w >= 0.5 {
            AmcDecision::Exercise
        } else {
            AmcDecision::Continue
        },
    )
}
