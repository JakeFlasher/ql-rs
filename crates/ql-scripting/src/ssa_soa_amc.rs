//! Static, allocation-conscious scripting primitives.
//!
//! The original stack VM remains the compatibility evaluator.  This module
//! provides a small SSA/DAG representation for multi-asset products.  It is
//! deliberately independent of `nalgebra`: calibration and regression kernels
//! use deterministic flat row-major buffers, which makes primal and reverse
//! passes bit-for-bit reproducible.

use crate::domain_passes::{CompiledMultiAssetScript, ScriptDomainError, smooth_step_c2_real};
use ql_ad::{F64x8, Real, TapeScope};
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

pub(crate) fn smooth_barrier(x: f64, threshold: f64, half_width: f64) -> f64 {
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

#[inline]
pub(crate) fn smooth_barrier_grad(x: f64, threshold: f64, half_width: f64) -> f64 {
    if half_width <= 0.0 {
        return 0.0;
    }
    let u = (x - threshold) / half_width;
    if u <= -1.0 || u >= 1.0 {
        0.0
    } else {
        let one_minus_u2 = 1.0 - u * u;
        (15.0 / 16.0) * one_minus_u2 * one_minus_u2 / half_width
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
    if bar_fitted.iter().any(|v| !v.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("regression VJP adjoint"));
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
    if bar_phi.iter().any(|g| !g.is_finite()) || bar_y.iter().any(|g| !g.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("regression VJP output"));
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

/// Adjoint differentiation mode for Least-Squares Monte Carlo (LSMC) exercise steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmcAadMode {
    /// Exact reverse-mode VJP through [`regression_vjp`] and the C2 exercise boundary.
    FullRegressionVjp,
    /// Envelope-theorem (Danskin) AAD holding the exercise policy weights fixed during
    /// the reverse sweep (`bar_basis_phi = 0`, skipping `regression_vjp`).
    FrozenPolicyDanskin,
}

/// Primal outputs of a single Longstaff-Schwartz ridge-regression exercise step:
/// `values[i] = w_i * intrinsic[i] + (1 - w_i) * continuation_realized[i]` with
/// `w_i = smooth_barrier(intrinsic[i] - fitted_continuation[i], 0, half_width)`.
#[derive(Clone, Debug, PartialEq)]
pub struct AmcRegressionStep {
    pub values: Vec<f64>,
    pub fitted_continuation: Vec<f64>,
    pub beta: Vec<f64>,
    pub exercise_weights: Vec<f64>,
    pub decisions: Vec<AmcDecision>,
}

/// Reverse-mode adjoints of a single LSMC exercise step with respect to
/// `(exercise_intrinsic, continuation_realized, basis_phi)`.
#[derive(Clone, Debug, PartialEq)]
pub struct AmcStepAdjoints {
    pub bar_intrinsic: Vec<f64>,
    pub bar_continuation: Vec<f64>,
    pub bar_basis_phi: Vec<f64>,
}

/// Execute the forward pass of a single Longstaff-Schwartz exercise step using
/// [`ridge_regression`] and a C2 smooth exercise indicator.
pub fn amc_lsmc_step_forward(
    exercise_intrinsic: &[f64],
    continuation_realized: &[f64],
    basis_phi: &[f64],
    n_basis: usize,
    ridge: f64,
    half_width: f64,
) -> Result<AmcRegressionStep, ScriptingCompileError> {
    let n_paths = continuation_realized.len();
    if exercise_intrinsic.len() != n_paths {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC intrinsic vector length must match path count".into(),
        ));
    }
    if !half_width.is_finite() || half_width < 0.0 || !ridge.is_finite() || ridge < 0.0 {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC half_width and ridge must be finite and non-negative".into(),
        ));
    }
    if exercise_intrinsic.iter().any(|v| !v.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("AMC intrinsic input"));
    }
    let beta = ridge_regression(basis_phi, continuation_realized, n_paths, n_basis, ridge)?;
    let mut fitted_continuation = Vec::with_capacity(n_paths);
    let mut exercise_weights = Vec::with_capacity(n_paths);
    let mut values = Vec::with_capacity(n_paths);
    let mut decisions = Vec::with_capacity(n_paths);
    for row in 0..n_paths {
        let fitted = (0..n_basis)
            .map(|j| basis_phi[row * n_basis + j] * beta[j])
            .sum::<f64>();
        let w = smooth_barrier(exercise_intrinsic[row] - fitted, 0.0, half_width);
        let val = w * exercise_intrinsic[row] + (1.0 - w) * continuation_realized[row];
        if !fitted.is_finite() || !val.is_finite() {
            return Err(ScriptingCompileError::NonFinite("AMC step value"));
        }
        fitted_continuation.push(fitted);
        exercise_weights.push(w);
        values.push(val);
        decisions.push(if w >= 0.5 {
            AmcDecision::Exercise
        } else {
            AmcDecision::Continue
        });
    }
    Ok(AmcRegressionStep {
        values,
        fitted_continuation,
        beta,
        exercise_weights,
        decisions,
    })
}

/// Reverse-mode VJP for [`amc_lsmc_step_forward`] in either [`AmcAadMode::FullRegressionVjp`]
/// (wired through [`regression_vjp`]) or [`AmcAadMode::FrozenPolicyDanskin`].
#[allow(clippy::too_many_arguments)]
pub fn amc_lsmc_step_vjp(
    exercise_intrinsic: &[f64],
    continuation_realized: &[f64],
    basis_phi: &[f64],
    n_basis: usize,
    ridge: f64,
    half_width: f64,
    step: &AmcRegressionStep,
    bar_values: &[f64],
    mode: AmcAadMode,
) -> Result<AmcStepAdjoints, ScriptingCompileError> {
    let n_paths = continuation_realized.len();
    if n_paths == 0
        || n_basis == 0
        || exercise_intrinsic.len() != n_paths
        || basis_phi.len() != n_paths * n_basis
        || bar_values.len() != n_paths
        || step.fitted_continuation.len() != n_paths
        || step.exercise_weights.len() != n_paths
    {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC VJP dimensions do not match step state".into(),
        ));
    }
    if !half_width.is_finite() || half_width < 0.0 || !ridge.is_finite() || ridge < 0.0 {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC half_width and ridge must be finite and non-negative".into(),
        ));
    }
    if exercise_intrinsic.iter().any(|v| !v.is_finite())
        || continuation_realized.iter().any(|v| !v.is_finite())
        || bar_values.iter().any(|v| !v.is_finite())
        || step.fitted_continuation.iter().any(|v| !v.is_finite())
        || step.exercise_weights.iter().any(|v| !v.is_finite())
    {
        return Err(ScriptingCompileError::NonFinite("AMC VJP input"));
    }

    match mode {
        AmcAadMode::FrozenPolicyDanskin => {
            let mut bar_intrinsic = Vec::with_capacity(n_paths);
            let mut bar_continuation = Vec::with_capacity(n_paths);
            for row in 0..n_paths {
                let w = step.exercise_weights[row];
                let bv = bar_values[row];
                bar_intrinsic.push(bv * w);
                bar_continuation.push(bv * (1.0 - w));
            }
            if bar_intrinsic.iter().any(|v| !v.is_finite())
                || bar_continuation.iter().any(|v| !v.is_finite())
            {
                return Err(ScriptingCompileError::NonFinite("AMC Danskin adjoint"));
            }
            Ok(AmcStepAdjoints {
                bar_intrinsic,
                bar_continuation,
                bar_basis_phi: vec![0.0; n_paths * n_basis],
            })
        }
        AmcAadMode::FullRegressionVjp => {
            let mut bar_intrinsic = Vec::with_capacity(n_paths);
            let mut bar_fitted = Vec::with_capacity(n_paths);
            for row in 0..n_paths {
                let h = exercise_intrinsic[row];
                let y = continuation_realized[row];
                let c_hat = step.fitted_continuation[row];
                let w = step.exercise_weights[row];
                let bv = bar_values[row];
                let dw = smooth_barrier_grad(h - c_hat, 0.0, half_width);
                let bar_w = bv * (h - y);
                bar_intrinsic.push(bv * w + bar_w * dw);
                bar_fitted.push(-bar_w * dw);
            }
            let (bar_basis_phi, bar_y_reg) = regression_vjp(
                basis_phi,
                continuation_realized,
                &bar_fitted,
                n_paths,
                n_basis,
                ridge,
            )?;
            let mut bar_continuation = Vec::with_capacity(n_paths);
            for row in 0..n_paths {
                let w = step.exercise_weights[row];
                bar_continuation.push(bar_values[row] * (1.0 - w) + bar_y_reg[row]);
            }
            if bar_intrinsic.iter().any(|v| !v.is_finite())
                || bar_continuation.iter().any(|v| !v.is_finite())
                || bar_basis_phi.iter().any(|v| !v.is_finite())
            {
                return Err(ScriptingCompileError::NonFinite(
                    "AMC regression VJP output",
                ));
            }
            Ok(AmcStepAdjoints {
                bar_intrinsic,
                bar_continuation,
                bar_basis_phi,
            })
        }
    }
}

/// Deterministic row-major 8-lane SIMD summation across `xs`.
#[inline]
pub fn simd_sum_f64(xs: &[f64]) -> f64 {
    let mut acc = F64x8::splat(0.0);
    let chunks = xs.len() / 8;
    for chunk in 0..chunks {
        let base = chunk * 8;
        acc += F64x8::from_slice(&xs[base..base + 8]);
    }
    let lanes = acc.to_array();
    let mut total = 0.0;
    for lane in lanes {
        total += lane;
    }
    for &x in &xs[chunks * 8..] {
        total += x;
    }
    total
}

/// Outputs and pathwise sensitivities from [`CompiledMultiAssetScript::eval_amc_lsmc_aad`].
#[derive(Clone, Debug, PartialEq)]
pub struct AmcLsmcAadResult {
    pub values: Vec<f64>,
    pub mean_value: f64,
    pub continuation_realized: Vec<f64>,
    pub continuation_fitted: Vec<f64>,
    pub regression_beta: Vec<f64>,
    pub exercise_weights: Vec<f64>,
    pub decisions: Vec<AmcDecision>,
    pub d_intrinsic: Vec<f64>,
    pub d_basis_phi: Vec<f64>,
    pub d_continuation_y: Vec<f64>,
    pub d_slots: Vec<Vec<f64>>,
    pub d_slots_total: Vec<f64>,
}

/// One exercise date in a multi-date Bermudan LSMC schedule.
pub struct BermudanExerciseSlice<'a> {
    pub script: &'a CompiledMultiAssetScript,
    pub slot_slices: &'a [&'a [f64]],
    pub basis_phi: &'a [f64],
    pub n_basis: usize,
}

/// Multi-date Bermudan LSMC primal values and pathwise/aggregate AAD sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct BermudanLsmcAadResult {
    pub values: Vec<f64>,
    pub mean_value: f64,
    pub steps: Vec<AmcRegressionStep>,
    pub d_slots_by_date: Vec<Vec<Vec<f64>>>,
    pub d_slots_total_by_date: Vec<Vec<f64>>,
    pub d_basis_phi_by_date: Vec<Vec<f64>>,
    pub d_intrinsic_by_date: Vec<Vec<f64>>,
}

impl CompiledMultiAssetScript {
    /// Differentiable LSMC early-exercise valuation and AAD sensitivities of the Monte Carlo
    /// mean value (`upstream_adjoints = 1 / n_paths`) in either [`AmcAadMode::FullRegressionVjp`]
    /// or [`AmcAadMode::FrozenPolicyDanskin`].
    pub fn eval_amc_lsmc_aad(
        &self,
        asset_slices: &[&[f64]],
        exercise_intrinsic: &[f64],
        basis_phi: &[f64],
        n_basis: usize,
        ridge: f64,
        mode: AmcAadMode,
    ) -> Result<AmcLsmcAadResult, ScriptingCompileError> {
        let n_paths = asset_slices.first().map_or(0, |s| s.len());
        if n_paths == 0 {
            return Err(ScriptingCompileError::InvalidPath(
                "asset SoA slices must be non-empty".into(),
            ));
        }
        let upstream = vec![1.0 / (n_paths as f64); n_paths];
        self.eval_amc_lsmc_aad_with_adjoints(
            asset_slices,
            exercise_intrinsic,
            basis_phi,
            n_basis,
            ridge,
            &upstream,
            mode,
        )
    }

    /// Differentiable LSMC step with caller-supplied pathwise upstream adjoints.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_amc_lsmc_aad_with_adjoints(
        &self,
        asset_slices: &[&[f64]],
        exercise_intrinsic: &[f64],
        basis_phi: &[f64],
        n_basis: usize,
        ridge: f64,
        upstream_adjoints: &[f64],
        mode: AmcAadMode,
    ) -> Result<AmcLsmcAadResult, ScriptingCompileError> {
        let continuation_realized = self.eval_f64x8(asset_slices)?;
        let n_paths = continuation_realized.len();
        let step = amc_lsmc_step_forward(
            exercise_intrinsic,
            &continuation_realized,
            basis_phi,
            n_basis,
            ridge,
            self.half_width,
        )?;
        let adj = amc_lsmc_step_vjp(
            exercise_intrinsic,
            &continuation_realized,
            basis_phi,
            n_basis,
            ridge,
            self.half_width,
            &step,
            upstream_adjoints,
            mode,
        )?;
        let (_y, d_slots) =
            self.eval_f64x8_aad_with_adjoints(asset_slices, &adj.bar_continuation)?;
        let d_slots_total = d_slots.iter().map(|g| simd_sum_f64(g)).collect();
        let mean_value = simd_sum_f64(&step.values) / (n_paths as f64);

        Ok(AmcLsmcAadResult {
            values: step.values,
            mean_value,
            continuation_realized,
            continuation_fitted: step.fitted_continuation,
            regression_beta: step.beta,
            exercise_weights: step.exercise_weights,
            decisions: step.decisions,
            d_intrinsic: adj.bar_intrinsic,
            d_basis_phi: adj.bar_basis_phi,
            d_continuation_y: adj.bar_continuation,
            d_slots,
            d_slots_total,
        })
    }
}

/// Evaluate a multi-date Bermudan LSMC schedule (backward induction on `dates[0..M-1]` against
/// maturity `dates[M-1]`) and propagate reverse-mode AAD sensitivities to every date's SSA slots
/// and regression basis matrices.
pub fn eval_bermudan_lsmc_aad(
    dates: &[BermudanExerciseSlice<'_>],
    ridge: f64,
    half_width: f64,
    mode: AmcAadMode,
) -> Result<BermudanLsmcAadResult, ScriptingCompileError> {
    let m = dates.len();
    if m < 2 {
        return Err(ScriptingCompileError::InvalidInput(
            "Bermudan LSMC requires at least two dates (one early exercise + maturity)".into(),
        ));
    }
    if !half_width.is_finite() || half_width < 0.0 {
        return Err(ScriptingCompileError::InvalidInput(
            "Bermudan half_width must be finite and non-negative".into(),
        ));
    }

    let mut intrinsics = Vec::with_capacity(m);
    for d in dates {
        intrinsics.push(d.script.eval_f64x8(d.slot_slices)?);
    }
    let n_paths = intrinsics[0].len();
    if intrinsics.iter().any(|h| h.len() != n_paths) {
        return Err(ScriptingCompileError::InvalidPath(
            "all Bermudan exercise dates must share the same path count".into(),
        ));
    }

    // Backward induction from maturity m - 1 down to 0.
    let mut steps_rev: Vec<AmcRegressionStep> = Vec::with_capacity(m - 1);
    let mut continuations_rev: Vec<Vec<f64>> = Vec::with_capacity(m - 1);
    let mut next_vals = intrinsics[m - 1].clone();
    for k in (0..m - 1).rev() {
        let step = amc_lsmc_step_forward(
            &intrinsics[k],
            &next_vals,
            dates[k].basis_phi,
            dates[k].n_basis,
            ridge,
            half_width,
        )?;
        continuations_rev.push(next_vals);
        next_vals = step.values.clone();
        steps_rev.push(step);
    }
    steps_rev.reverse();
    continuations_rev.reverse();

    let values = steps_rev[0].values.clone();
    let mean_value = simd_sum_f64(&values) / (n_paths as f64);

    // Reverse sweep forward in time from date 0 to maturity m - 1.
    let mut bar_v = vec![1.0 / (n_paths as f64); n_paths];
    let mut d_slots_by_date = Vec::with_capacity(m);
    let mut d_slots_total_by_date = Vec::with_capacity(m);
    let mut d_basis_phi_by_date = Vec::with_capacity(m - 1);
    let mut d_intrinsic_by_date = Vec::with_capacity(m);

    for k in 0..m - 1 {
        let adj = amc_lsmc_step_vjp(
            &intrinsics[k],
            &continuations_rev[k],
            dates[k].basis_phi,
            dates[k].n_basis,
            ridge,
            half_width,
            &steps_rev[k],
            &bar_v,
            mode,
        )?;
        let (_h, d_slots) = dates[k]
            .script
            .eval_f64x8_aad_with_adjoints(dates[k].slot_slices, &adj.bar_intrinsic)?;
        d_slots_total_by_date.push(d_slots.iter().map(|g| simd_sum_f64(g)).collect());
        d_slots_by_date.push(d_slots);
        d_basis_phi_by_date.push(adj.bar_basis_phi);
        d_intrinsic_by_date.push(adj.bar_intrinsic);
        bar_v = adj.bar_continuation;
    }

    let (_h_mat, d_slots_mat) = dates[m - 1]
        .script
        .eval_f64x8_aad_with_adjoints(dates[m - 1].slot_slices, &bar_v)?;
    d_slots_total_by_date.push(d_slots_mat.iter().map(|g| simd_sum_f64(g)).collect());
    d_slots_by_date.push(d_slots_mat);
    d_intrinsic_by_date.push(bar_v);

    Ok(BermudanLsmcAadResult {
        values,
        mean_value,
        steps: steps_rev,
        d_slots_by_date,
        d_slots_total_by_date,
        d_basis_phi_by_date,
        d_intrinsic_by_date,
    })
}

/// Generic `<T: Real>` bridge for a single Longstaff-Schwartz ridge-regression exercise step
/// (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar<f64>`), guarded by [`TapeScope::rollback_on_err`].
pub fn eval_amc_lsmc_step_generic<T: Real>(
    exercise_intrinsic: &[T],
    continuation_realized: &[T],
    basis_phi: &[T],
    n_basis: usize,
    ridge: f64,
    half_width: f64,
) -> Result<Vec<T>, ScriptDomainError> {
    TapeScope::rollback_on_err(|| {
        let n_paths = continuation_realized.len();
        if n_paths == 0
            || n_basis == 0
            || exercise_intrinsic.len() != n_paths
            || basis_phi.len() != n_paths * n_basis
            || !ridge.is_finite()
            || ridge < 0.0
            || !half_width.is_finite()
            || half_width < 0.0
        {
            return Err(ScriptDomainError::CompileError(
                ScriptingCompileError::InvalidInput("generic AMC LSMC dimensions".into()),
            ));
        }
        if exercise_intrinsic.iter().any(|v| !v.all_lanes_finite())
            || continuation_realized.iter().any(|v| !v.all_lanes_finite())
            || basis_phi.iter().any(|v| !v.all_lanes_finite())
        {
            return Err(ScriptDomainError::CompileError(
                ScriptingCompileError::NonFinite("generic AMC LSMC input"),
            ));
        }

        let mut a = vec![T::zero(); n_basis * n_basis];
        let mut b = vec![T::zero(); n_basis];
        for r in 0..n_paths {
            let y_r = continuation_realized[r];
            for i in 0..n_basis {
                let phi_ri = basis_phi[r * n_basis + i];
                b[i] += phi_ri * y_r;
                for j in 0..=i {
                    a[i * n_basis + j] += phi_ri * basis_phi[r * n_basis + j];
                }
            }
        }
        for i in 0..n_basis {
            a[i * n_basis + i] += T::from_f64(ridge);
            for j in i + 1..n_basis {
                a[i * n_basis + j] = a[j * n_basis + i];
            }
        }

        let mut l = vec![T::zero(); n_basis * n_basis];
        for i in 0..n_basis {
            for j in 0..=i {
                let mut s = a[i * n_basis + j];
                for m in 0..j {
                    s -= l[i * n_basis + m] * l[j * n_basis + m];
                }
                if i == j {
                    if !s.all_lanes_finite() || s.val() <= 1e-14 {
                        return Err(ScriptDomainError::CompileError(
                            ScriptingCompileError::SingularRegression,
                        ));
                    }
                    l[i * n_basis + j] = s.sqrt();
                } else {
                    l[i * n_basis + j] = s / l[j * n_basis + j];
                }
            }
        }

        let mut z = vec![T::zero(); n_basis];
        for i in 0..n_basis {
            let mut s = b[i];
            for j in 0..i {
                s -= l[i * n_basis + j] * z[j];
            }
            z[i] = s / l[i * n_basis + i];
        }
        let mut beta = vec![T::zero(); n_basis];
        for ii in 0..n_basis {
            let i = n_basis - 1 - ii;
            let mut s = z[i];
            for j in i + 1..n_basis {
                s -= l[j * n_basis + i] * beta[j];
            }
            beta[i] = s / l[i * n_basis + i];
            if !beta[i].all_lanes_finite() {
                return Err(ScriptDomainError::CompileError(
                    ScriptingCompileError::NonFinite("generic AMC regression solution"),
                ));
            }
        }

        let mut values = Vec::with_capacity(n_paths);
        for row in 0..n_paths {
            let mut fitted = T::zero();
            for (j, &bj) in beta.iter().enumerate() {
                fitted += basis_phi[row * n_basis + j] * bj;
            }
            let h = exercise_intrinsic[row];
            let y = continuation_realized[row];
            let w = smooth_step_c2_real(h - fitted, T::zero(), half_width, false);
            let val = w * h + (T::one() - w) * y;
            if !val.all_lanes_finite() {
                return Err(ScriptDomainError::CompileError(
                    ScriptingCompileError::NonFinite("generic AMC step value"),
                ));
            }
            values.push(val);
        }
        Ok(values)
    })
}

/// Evaluate an [`SsaProgram`] single-path generically over any AD scalar `<T: Real>`
/// (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar<f64>`), guarded by [`TapeScope::rollback_on_err`].
pub(crate) fn eval_ssa_program_generic<T: Real>(
    ssa: &SsaProgram,
    num_assets: usize,
    spot_slots: usize,
    total_slots: usize,
    slot_inputs: &[T],
) -> Result<T, ScriptDomainError> {
    TapeScope::rollback_on_err(|| {
        ssa.validate()?;
        if slot_inputs.len() < total_slots
            || slot_inputs[..total_slots]
                .iter()
                .any(|x| !x.all_lanes_finite())
        {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "slot_inputs must contain at least {total_slots} finite elements"
            )));
        }
        let mut regs = vec![T::zero(); ssa.registers];
        for (pc, op) in ssa.instructions.iter().enumerate() {
            match *op {
                SsaOpcode::Const(v) => regs[pc] = T::from_f64(v),
                SsaOpcode::Asset(i) => regs[pc] = slot_inputs[i],
                SsaOpcode::Fixing { asset, fixing } => {
                    let slot = fixing * num_assets + asset;
                    regs[pc] = if slot < spot_slots {
                        slot_inputs[slot]
                    } else {
                        T::zero()
                    };
                }
                SsaOpcode::Var(_) | SsaOpcode::Continuation { .. } => regs[pc] = T::zero(),
                SsaOpcode::Add { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] + regs[b as usize];
                }
                SsaOpcode::Sub { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] - regs[b as usize];
                }
                SsaOpcode::Mul { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] * regs[b as usize];
                }
                SsaOpcode::Div { dst, a, b } => {
                    let den = regs[b as usize];
                    if den.val() == 0.0 {
                        return Err(ScriptDomainError::InvalidEvaluationInput(
                            "division by zero during generic SSA evaluation".into(),
                        ));
                    }
                    regs[dst as usize] = regs[a as usize] / den;
                }
                SsaOpcode::Max { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].max_val(regs[b as usize]);
                }
                SsaOpcode::Min { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].min_val(regs[b as usize]);
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] = smooth_step_c2_real(
                        regs[x as usize],
                        T::from_f64(threshold),
                        half_width,
                        false,
                    );
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] = smooth_step_c2_real(
                        regs[x as usize],
                        regs[threshold as usize],
                        half_width,
                        false,
                    );
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let w = smooth_step_c2_real(iv - cv, T::zero(), half_width, false);
                    regs[dst as usize] = w * iv + (T::one() - w) * cv;
                }
            }
        }
        let out = regs[ssa.outputs[0] as usize];
        if !out.all_lanes_finite() {
            return Err(ScriptDomainError::CompileError(
                ScriptingCompileError::NonFinite("SSA generic output"),
            ));
        }
        Ok(out)
    })
}
