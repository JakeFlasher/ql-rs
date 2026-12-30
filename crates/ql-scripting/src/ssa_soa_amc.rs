//! Static, allocation-conscious scripting primitives.
//!
//! The original stack VM remains the compatibility evaluator.  This module
//! provides a small SSA/DAG representation for multi-asset products.  It is
//! deliberately independent of `nalgebra`: calibration and regression kernels
//! use deterministic flat row-major buffers, which makes primal and reverse
//! passes bit-for-bit reproducible.

use crate::domain_passes::{
    AmcTargetKind, CompiledAmcNode, CompiledMultiAssetScript, ScriptDomainError,
    smooth_step_c2_real,
};
use crate::parser::normalize_zero;
use ql_ad::{F64x8, Real, ScaledJetCoeff as Wide, TapeScope};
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
    Ln(Box<Self>),
    Exp(Box<Self>),
    Sqrt(Box<Self>),
    Abs(Box<Self>),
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
    pub fn ln(self) -> Self {
        Self::Ln(Box::new(self))
    }
    pub fn exp(self) -> Self {
        Self::Exp(Box::new(self))
    }
    pub fn sqrt(self) -> Self {
        Self::Sqrt(Box::new(self))
    }
    pub fn abs(self) -> Self {
        Self::Abs(Box::new(self))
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
    Ln {
        dst: u16,
        x: u16,
    },
    Exp {
        dst: u16,
        x: u16,
    },
    Sqrt {
        dst: u16,
        x: u16,
    },
    Abs {
        dst: u16,
        x: u16,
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
            regs: SsaBuilder::new(self.max_registers),
            num_assets: 0,
            num_vars: 0,
            fixing_count: 0,
        };
        let mut outputs = Vec::with_capacity(expressions.len());
        for expr in expressions {
            outputs.push(c.emit(expr, self)?);
        }
        Ok(SsaProgram {
            registers: c.regs.instructions.len(),
            instructions: c.regs.instructions,
            outputs,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SsaKey {
    Const(u64),
    Asset(usize),
    Fixing {
        asset: usize,
        fixing: usize,
    },
    Var(usize),
    Add(u16, u16),
    Sub(u16, u16),
    Mul(u16, u16),
    Div(u16, u16),
    Max(u16, u16),
    Min(u16, u16),
    Ln(u16),
    Exp(u16),
    Sqrt(u16),
    Abs(u16),
    SmoothBarrier {
        x: u16,
        threshold: u64,
        half_width: u64,
    },
    SmoothStep {
        x: u16,
        threshold: u16,
        half_width: u64,
    },
}

// Shared by the expression and event compilers. Exercise nodes and their
// cash prefixes need dedicated registers even for identical operands.
pub(crate) struct SsaBuilder {
    pub(crate) instructions: Vec<SsaOpcode>,
    memo: HashMap<SsaKey, u16>,
    limit: usize,
}

impl SsaBuilder {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            instructions: Vec::new(),
            memo: HashMap::new(),
            limit: limit.min(u16::MAX as usize),
        }
    }

    pub(crate) fn push_op(
        &mut self,
        make: impl FnOnce(u16) -> SsaOpcode,
    ) -> Result<u16, ScriptingCompileError> {
        let next = self.instructions.len();
        if next >= self.limit {
            return Err(ScriptingCompileError::RegisterOverflow {
                needed: next + 1,
                limit: self.limit,
            });
        }
        let dst = next as u16;
        self.instructions.push(make(dst));
        Ok(dst)
    }

    pub(crate) fn intern(
        &mut self,
        key: SsaKey,
        make: impl FnOnce(u16) -> SsaOpcode,
    ) -> Result<u16, ScriptingCompileError> {
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.push_op(make)?;
        self.memo.insert(key, dst);
        Ok(dst)
    }

    pub(crate) fn emit_const(&mut self, value: f64) -> Result<u16, ScriptingCompileError> {
        if !value.is_finite() {
            return Err(ScriptingCompileError::NonFinite("SSA constant"));
        }
        let v = normalize_zero(value);
        self.intern(SsaKey::Const(v.to_bits()), |_| SsaOpcode::Const(v))
    }

    pub(crate) fn emit_asset(&mut self, slot: usize) -> Result<u16, ScriptingCompileError> {
        self.intern(SsaKey::Asset(slot), |_| SsaOpcode::Asset(slot))
    }

    pub(crate) fn emit_barrier(
        &mut self,
        x: u16,
        threshold: f64,
        half_width: f64,
    ) -> Result<u16, ScriptingCompileError> {
        let threshold = normalize_zero(threshold);
        let half_width = normalize_zero(half_width);
        self.intern(
            SsaKey::SmoothBarrier {
                x,
                threshold: threshold.to_bits(),
                half_width: half_width.to_bits(),
            },
            |dst| SsaOpcode::SmoothBarrier {
                dst,
                x,
                threshold,
                half_width,
            },
        )
    }

    pub(crate) fn emit_step(
        &mut self,
        x: u16,
        threshold: u16,
        half_width: f64,
    ) -> Result<u16, ScriptingCompileError> {
        let half_width = normalize_zero(half_width);
        self.intern(
            SsaKey::SmoothStep {
                x,
                threshold,
                half_width: half_width.to_bits(),
            },
            |dst| SsaOpcode::SmoothStep {
                dst,
                x,
                threshold,
                half_width,
            },
        )
    }
}

struct CompileState {
    regs: SsaBuilder,
    num_assets: usize,
    num_vars: usize,
    fixing_count: usize,
}

impl CompileState {
    fn emit(
        &mut self,
        e: &MultiAssetExpr,
        cfg: &SsaCompiler,
    ) -> Result<u16, ScriptingCompileError> {
        // Fold a known subtree into one register before emitting its operands.
        if let Some(value) = fold_constant(e, cfg) {
            return self.regs.emit_const(value);
        }
        match e {
            MultiAssetExpr::Const(_) | MultiAssetExpr::Constant(_) => {
                Err(ScriptingCompileError::NonFinite("constant"))
            }
            MultiAssetExpr::Spot => {
                self.num_assets = self.num_assets.max(1);
                self.regs.emit_asset(0)
            }
            MultiAssetExpr::Asset(i) => {
                self.num_assets = self.num_assets.max(slot_count(*i)?);
                self.regs.emit_asset(*i)
            }
            MultiAssetExpr::Fixing { asset, fixing } => {
                if cfg.historical.get(*asset, *fixing).is_some() {
                    // Finite historical fixings have already folded to constants.
                    return Err(ScriptingCompileError::NonFinite("historical fixing"));
                }
                self.num_assets = self.num_assets.max(slot_count(*asset)?);
                self.fixing_count = self.fixing_count.max(slot_count(*fixing)?);
                self.regs.intern(
                    SsaKey::Fixing {
                        asset: *asset,
                        fixing: *fixing,
                    },
                    |_| SsaOpcode::Fixing {
                        asset: *asset,
                        fixing: *fixing,
                    },
                )
            }
            MultiAssetExpr::Historical { asset, time, value } => {
                if !time.is_finite() || !value.is_finite() {
                    return Err(ScriptingCompileError::NonFinite("historical fixing"));
                }
                // Future observations use the live asset.
                self.num_assets = self.num_assets.max(slot_count(*asset)?);
                self.regs.emit_asset(*asset)
            }
            MultiAssetExpr::Var(i) => {
                self.num_vars = self.num_vars.max(slot_count(*i)?);
                self.regs.intern(SsaKey::Var(*i), |_| SsaOpcode::Var(*i))
            }
            MultiAssetExpr::Add(a, b) => self.bin(
                a,
                b,
                SsaKey::Add,
                |dst, a, b| SsaOpcode::Add { dst, a, b },
                cfg,
            ),
            MultiAssetExpr::Sub(a, b) => self.bin(
                a,
                b,
                SsaKey::Sub,
                |dst, a, b| SsaOpcode::Sub { dst, a, b },
                cfg,
            ),
            MultiAssetExpr::Mul(a, b) => self.bin(
                a,
                b,
                SsaKey::Mul,
                |dst, a, b| SsaOpcode::Mul { dst, a, b },
                cfg,
            ),
            MultiAssetExpr::Div(a, b) => self.bin(
                a,
                b,
                SsaKey::Div,
                |dst, a, b| SsaOpcode::Div { dst, a, b },
                cfg,
            ),
            MultiAssetExpr::Max(a, b) => self.bin(
                a,
                b,
                SsaKey::Max,
                |dst, a, b| SsaOpcode::Max { dst, a, b },
                cfg,
            ),
            MultiAssetExpr::Min(a, b) => self.bin(
                a,
                b,
                SsaKey::Min,
                |dst, a, b| SsaOpcode::Min { dst, a, b },
                cfg,
            ),
            MultiAssetExpr::Ln(x) => {
                let rx = self.emit(x, cfg)?;
                self.regs
                    .intern(SsaKey::Ln(rx), |dst| SsaOpcode::Ln { dst, x: rx })
            }
            MultiAssetExpr::Exp(x) => {
                let rx = self.emit(x, cfg)?;
                self.regs
                    .intern(SsaKey::Exp(rx), |dst| SsaOpcode::Exp { dst, x: rx })
            }
            MultiAssetExpr::Sqrt(x) => {
                let rx = self.emit(x, cfg)?;
                self.regs
                    .intern(SsaKey::Sqrt(rx), |dst| SsaOpcode::Sqrt { dst, x: rx })
            }
            MultiAssetExpr::Abs(x) => {
                let rx = self.emit(x, cfg)?;
                self.regs
                    .intern(SsaKey::Abs(rx), |dst| SsaOpcode::Abs { dst, x: rx })
            }
            MultiAssetExpr::Barrier {
                x,
                threshold,
                half_width,
            } => {
                if !threshold.is_finite() || !finite_nonnegative(*half_width) {
                    return Err(ScriptingCompileError::InvalidInput(
                        "barrier width/threshold".into(),
                    ));
                }
                let x = self.emit(x, cfg)?;
                self.regs.emit_barrier(x, *threshold, *half_width)
            }
            MultiAssetExpr::SmoothStep {
                x,
                threshold,
                half_width,
            } => {
                if !finite_nonnegative(*half_width) {
                    return Err(ScriptingCompileError::InvalidInput("smooth width".into()));
                }
                let x = self.emit(x, cfg)?;
                let th = self.emit(threshold, cfg)?;
                self.regs.emit_step(x, th, *half_width)
            }
        }
    }
    fn bin<K, F>(
        &mut self,
        a: &MultiAssetExpr,
        b: &MultiAssetExpr,
        key: K,
        op: F,
        cfg: &SsaCompiler,
    ) -> Result<u16, ScriptingCompileError>
    where
        K: FnOnce(u16, u16) -> SsaKey,
        F: FnOnce(u16, u16, u16) -> SsaOpcode,
    {
        let ra = self.emit(a, cfg)?;
        let rb = self.emit(b, cfg)?;
        self.regs.intern(key(ra, rb), |dst| op(dst, ra, rb))
    }
}

fn slot_count(index: usize) -> Result<usize, ScriptingCompileError> {
    index
        .checked_add(1)
        .ok_or_else(|| ScriptingCompileError::InvalidInput("slot index overflow".into()))
}

fn finite_nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn fold_constant(e: &MultiAssetExpr, cfg: &SsaCompiler) -> Option<f64> {
    let value = match e {
        MultiAssetExpr::Const(x) | MultiAssetExpr::Constant(x) => Some(*x),
        MultiAssetExpr::Historical { time, value, .. } if time.is_finite() && *time <= 0.0 => {
            Some(*value)
        }
        MultiAssetExpr::Fixing { asset, fixing } => cfg.historical.get(*asset, *fixing),
        MultiAssetExpr::Add(a, b) => Some(fold_constant(a, cfg)? + fold_constant(b, cfg)?),
        MultiAssetExpr::Sub(a, b) => Some(fold_constant(a, cfg)? - fold_constant(b, cfg)?),
        MultiAssetExpr::Mul(a, b) => Some(fold_constant(a, cfg)? * fold_constant(b, cfg)?),
        MultiAssetExpr::Div(a, b) => Some(fold_constant(a, cfg)? / fold_constant(b, cfg)?),
        MultiAssetExpr::Max(a, b) => Some(fold_constant(a, cfg)?.max(fold_constant(b, cfg)?)),
        MultiAssetExpr::Min(a, b) => Some(fold_constant(a, cfg)?.min(fold_constant(b, cfg)?)),
        MultiAssetExpr::Ln(x) => {
            let v = fold_constant(x, cfg)?;
            (v > 0.0).then(|| v.ln())
        }
        MultiAssetExpr::Exp(x) => Some(fold_constant(x, cfg)?.exp()),
        MultiAssetExpr::Sqrt(x) => {
            let v = fold_constant(x, cfg)?;
            (v >= 0.0).then(|| v.sqrt())
        }
        MultiAssetExpr::Abs(x) => Some(fold_constant(x, cfg)?.abs()),
        MultiAssetExpr::Barrier {
            x,
            threshold,
            half_width,
        } if threshold.is_finite() && finite_nonnegative(*half_width) => Some(smooth_barrier(
            fold_constant(x, cfg)?,
            *threshold,
            *half_width,
        )),
        MultiAssetExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } if finite_nonnegative(*half_width) => Some(smooth_barrier(
            fold_constant(x, cfg)?,
            fold_constant(threshold, cfg)?,
            *half_width,
        )),
        _ => None,
    }?;
    value.is_finite().then_some(value)
}

pub(crate) fn smooth_barrier<T: Real>(x: T, threshold: T, half_width: f64) -> T {
    smooth_step_c2_real(x, threshold, half_width, false)
}

// A rounded exercise weight may equal one before the end of the band.
// Compute that small survival tail from the opposite direction.
#[inline]
pub(crate) fn survival_weight<T: Real>(diff: T, half_width: f64, exercise: T) -> T {
    if half_width > 0. && diff.val() > 0.5 * half_width {
        smooth_barrier(T::zero(), diff, half_width)
    } else {
        T::one() - exercise
    }
}

#[inline]
pub(crate) fn exercise_pair<T: Real>(diff: T, half_width: f64) -> (T, T) {
    let w = smooth_barrier(diff, T::zero(), half_width);
    (w, survival_weight(diff, half_width, w))
}

#[inline]
fn smooth_barrier_slope(diff: f64, half_width: f64) -> f64 {
    if diff.abs() >= half_width {
        return 0.;
    }
    let t = (half_width - diff.abs()) / half_width * 0.5;
    let z = t * (1. - t);
    15. * z * z
}

#[inline]
pub(crate) fn smooth_barrier_vjp(diff: f64, half_width: f64, seed: f64) -> f64 {
    let slope = smooth_barrier_slope(diff, half_width);
    if slope == 0. || seed == 0. {
        return 0.;
    }
    let g = slope / half_width;
    if g.is_normal() {
        seed * g
    } else {
        (Wide::from_f64(slope) * seed / half_width).to_f64()
    }
}

// Source registers are already validated. A single rounded addition
// suffices for two contributions. Keep low parts only for shared parents.
pub(crate) struct Adjoints<T> {
    high: Vec<T>,
    index: Vec<usize>,
    low: Vec<T>,
}
impl<T: Copy + Default + Add<Output = T> + Sub<Output = T> + std::ops::AddAssign> Adjoints<T> {
    pub(crate) fn new(script: &CompiledMultiAssetScript) -> Self {
        let n = script.ssa.registers;
        let mut uses = vec![0usize; n];
        let mut bump = |reg: u16| uses[reg as usize] += 1;
        use SsaOpcode::*;
        for op in &script.ssa.instructions {
            match *op {
                Add { a, b, .. }
                | Sub { a, b, .. }
                | Mul { a, b, .. }
                | Div { a, b, .. }
                | Min { a, b, .. }
                | Max { a, b, .. }
                | SmoothStep {
                    x: a, threshold: b, ..
                }
                | Exercise {
                    intrinsic: a,
                    continuation: b,
                    ..
                } => {
                    bump(a);
                    bump(b);
                }
                SmoothBarrier { x, .. }
                | Ln { x, .. }
                | Exp { x, .. }
                | Abs { x, .. }
                | Sqrt { x, .. } => bump(x),
                _ => {}
            }
        }
        // Basis registers receive both continuation and training seeds.
        for node in &script.amc_nodes {
            for &r in &node.basis_regs {
                uses[r as usize] += 2;
            }
            if let AmcTargetKind::DirectReg(target) = node.target_kind {
                uses[target as usize] += 1;
            }
            if let AmcTargetKind::ExerciseFuture {
                alive_before_reg, ..
            } = node.target_kind
            {
                uses[alive_before_reg as usize] += 1;
            }
        }
        let mut active = 0;
        for (i, u) in uses.iter_mut().enumerate() {
            if *u > 2 && !matches!(script.ssa.instructions.get(i), Some(Const(_) | Var(_))) {
                *u = active;
                active += 1;
            } else {
                *u = usize::MAX;
            }
        }
        Self {
            high: vec![T::default(); n],
            index: uses,
            low: vec![T::default(); active],
        }
    }
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.high.fill(T::default());
        self.low.fill(T::default());
    }
    #[inline]
    pub(crate) fn value(&self, r: usize) -> T {
        let k = self.index[r];
        if k == usize::MAX {
            self.high[r]
        } else {
            self.high[r] + self.low[k]
        }
    }
    #[inline]
    pub(crate) fn add(&mut self, r: usize, seed: T) {
        let prior = self.high[r];
        let total = prior + seed;
        self.high[r] = total;
        let k = self.index[r];
        if k != usize::MAX {
            let v = total - prior;
            self.low[k] += (prior - (total - v)) + (seed - v);
        }
    }
}

impl SsaProgram {
    pub fn validate(&self) -> Result<(), ScriptingCompileError> {
        self.validate_with_continuations(0, None)
    }

    fn valid_amc_target(&self, node: &CompiledAmcNode, defined: impl Fn(u16) -> bool) -> bool {
        if !finite_nonnegative(node.half_width)
            || node.basis_regs.is_empty()
            || !node.basis_regs.iter().copied().all(&defined)
        {
            return false;
        }
        let AmcTargetKind::ExerciseFuture {
            pv_before_reg,
            alive_before_reg,
            exercise_payoff_reg,
            weight_reg,
        } = node.target_kind
        else {
            return matches!(node.target_kind, AmcTargetKind::DirectReg(target) if defined(target));
        };
        // A mask must select this exercise's payoff-minus-continuation barrier.
        let Some(SsaOpcode::SmoothBarrier {
            dst,
            x,
            threshold: 0.,
            half_width,
        }) = self.instructions.get(weight_reg as usize)
        else {
            return false;
        };
        defined(pv_before_reg)
            && matches!(self.instructions.get(pv_before_reg as usize), Some(SsaOpcode::Add { dst,.. }) if *dst == pv_before_reg)
            && defined(alive_before_reg)
            && defined(exercise_payoff_reg)
            && weight_reg > node.dst_reg
            && *dst == weight_reg
            && *half_width == node.half_width
            && matches!(self.instructions.get(*x as usize), Some(SsaOpcode::Sub { dst, a, b })
                if dst == x && *a == exercise_payoff_reg && *b == node.dst_reg)
    }

    pub(crate) fn validate_with_continuations(
        &self,
        external: usize,
        script: Option<&CompiledMultiAssetScript>,
    ) -> Result<(), ScriptingCompileError> {
        if self.registers == 0 || self.outputs.is_empty() {
            return Err(ScriptingCompileError::InvalidInput(
                "empty SSA program".into(),
            ));
        }
        if self.instructions.len() > self.registers || self.registers > u16::MAX as usize {
            return Err(ScriptingCompileError::InvalidInput(
                "register count out of range".into(),
            ));
        }
        let amc = script.filter(|s| s.has_amc_nodes());
        let mut next_node = 0;
        let mut written = vec![false; self.registers];
        for (pc, op) in self.instructions.iter().enumerate() {
            let defined = |r: u16| written.get(r as usize) == Some(&true);
            let (dst, valid) = match *op {
                SsaOpcode::Const(v) => (pc, v.is_finite()),
                SsaOpcode::Asset(i) => (pc, i < self.num_assets),
                SsaOpcode::Var(i) => (pc, i < self.num_vars),
                SsaOpcode::Fixing { asset, fixing } => {
                    (pc, asset < self.num_assets && fixing < self.fixing_count)
                }
                SsaOpcode::Add { dst, a, b }
                | SsaOpcode::Sub { dst, a, b }
                | SsaOpcode::Mul { dst, a, b }
                | SsaOpcode::Div { dst, a, b }
                | SsaOpcode::Max { dst, a, b }
                | SsaOpcode::Min { dst, a, b } => (dst as usize, defined(a) && defined(b)),
                SsaOpcode::Ln { dst, x }
                | SsaOpcode::Exp { dst, x }
                | SsaOpcode::Sqrt { dst, x }
                | SsaOpcode::Abs { dst, x } => (dst as usize, defined(x)),
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => (
                    dst as usize,
                    defined(x) && threshold.is_finite() && finite_nonnegative(half_width),
                ),
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => (
                    dst as usize,
                    defined(x) && defined(threshold) && finite_nonnegative(half_width),
                ),
                SsaOpcode::Continuation { dst, continuation } => {
                    if let Some(script) = amc {
                        // The coefficients and their pullbacks are indexed in declaration order.
                        let valid = script.amc_nodes.get(next_node).is_some_and(|node| {
                            node.id as usize == next_node
                                && node.id == continuation
                                && node.dst_reg == dst
                                && node.event_idx < script.num_events
                                && self.valid_amc_target(node, defined)
                        });
                        if !valid {
                            return Err(ScriptingCompileError::InvalidInput(format!(
                                "invalid AMC node at pc {pc}"
                            )));
                        }
                        next_node += 1;
                    }
                    (dst as usize, true)
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => (
                    dst as usize,
                    defined(intrinsic)
                        && (defined(continuation) || (continuation as usize) < external)
                        && finite_nonnegative(half_width),
                ),
            };
            if !valid || dst >= self.registers || written[dst] {
                return Err(ScriptingCompileError::InvalidInput(format!(
                    "invalid SSA instruction at pc {pc}"
                )));
            }
            written[dst] = true;
        }
        if amc.is_some_and(|s| next_node != s.amc_nodes.len()) {
            return Err(ScriptingCompileError::InvalidInput(
                "unbound AMC node".into(),
            ));
        }
        if self
            .outputs
            .iter()
            .any(|&r| written.get(r as usize) != Some(&true))
        {
            return Err(ScriptingCompileError::InvalidInput(
                "undefined SSA output".into(),
            ));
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
        self.validate_with_continuations(continuation_vals.map_or(0, <[f64]>::len), None)?;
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
                SsaOpcode::Ln { dst, x } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[x as usize][i].ln();
                    }
                }
                SsaOpcode::Exp { dst, x } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[x as usize][i].exp();
                    }
                }
                SsaOpcode::Sqrt { dst, x } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[x as usize][i].sqrt();
                    }
                }
                SsaOpcode::Abs { dst, x } => {
                    for i in 0..n {
                        regs[dst as usize][i] = regs[x as usize][i].abs();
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
                            .unwrap_or_else(|| regs[continuation as usize][i]);
                        let (w, survive) = exercise_pair(iv - cv, half_width);
                        regs[dst as usize][i] = w * iv + survive * cv;
                    }
                }
            }
        }
        if regs.iter().flatten().any(|x| !x.is_finite()) {
            return Err(ScriptingCompileError::NonFinite("SSA register"));
        }
        Ok(self
            .outputs
            .iter()
            .map(|&r| regs[r as usize].clone())
            .collect())
    }

    /// Compatibility entry point preserving the lane order of [`Self::eval_soa`].
    pub fn eval_f64x8(
        &self,
        assets: &[&[f64]],
        vars: &[f64],
        fixings: Option<&HistoricalFixings>,
    ) -> Result<Vec<Vec<f64>>, ScriptingCompileError> {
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
        let mut refs: Vec<&[f64]> = assets.iter().map(std::slice::from_ref).collect();
        if assets.is_empty() && self.num_assets == 0 {
            refs.push(&[0.0]); // Supply one path for constant programs.
        }
        self.eval_soa(&refs, vars, None)
            .map(|x| x.into_iter().map(|v| v[0]).collect())
    }
}

/// LDLᵀ solve in units X = phi / D and t = y / u. Keeping the solve
/// in these units avoids re-expanding a possibly unrepresentable factor.
pub(crate) struct RidgeFit<T> {
    factor: Vec<T>,
    beta: Vec<T>,
    scales: Vec<f64>,
    column: Option<Column>,
    response_scale: f64,
}

fn regression_scale(peak: f64, rows: usize) -> f64 {
    let square = peak * peak;
    // An accepted pivot can be ε times a column's squared norm. Keep it
    // normal so the ratio of a large off-diagonal to that pivot can fit.
    if peak == 0.
        || ((square * f64::EPSILON).is_normal() && (square * (rows as f64 + 1.)).is_finite())
    {
        1.
    } else {
        // A binary scale also preserves a one-tick difference between observations.
        f64::from_bits(peak.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
    }
}

// For one unregularized column, beta = x'y / x'x. The residual
// y_i - x_i beta must survive even when x_i/x_p or beta would underflow.
// Center it on the largest pivot via u_i = x_i/x_p, d_i = y_i - u_i y_p.
// The residual is d_i - u_i (u'd / u'u).
struct Column {
    pivot: usize,
    norm: Wide,
    beta: Wide,
    correction: Wide,
}

impl Column {
    fn coordinates<T: Real>(x: &[T], y: &[T], i: usize, p: usize) -> (Wide, Wide) {
        let (xi, t) = (x[i].val(), y[i].val());
        let (xp, yp) = (x[p].val(), y[p].val());
        if xi == xp {
            return (Wide::from_f64(1.), Wide::from_f64(t) - Wide::from_f64(yp));
        }
        let det = Wide::from_f64(xp) * t - Wide::from_f64(xi) * yp;
        (Wide::from_f64(xi) / xp, det / xp)
    }

    fn fit<T: Real>(phi: &[T], y: &[T], p: usize) -> Self {
        let xp = phi[p].val();
        let mut norm = Wide::ZERO;
        let mut dot = Wide::ZERO;
        let mut diff = Wide::ZERO;
        for i in 0..phi.len() {
            let (u, d) = Self::coordinates(phi, y, i, p);
            norm = norm + u * u;
            dot = dot + u * y[i].val();
            diff = diff + u * d;
        }
        Self {
            pivot: p,
            norm: norm * xp * xp,
            beta: dot / norm / xp,
            correction: diff / norm,
        }
    }

    fn residual(&self, x: &[f64], y: &[f64], i: usize) -> Wide {
        let (u, d) = Self::coordinates(x, y, i, self.pivot);
        d - u * self.correction
    }

    fn pullback(
        &self,
        phi: &[f64],
        y: &[f64],
        seed: RidgeSeed<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>), ScriptingCompileError> {
        let (v, projected) = match seed {
            RidgeSeed::Fitted(b) => {
                let col = Self::fit(phi, b, self.pivot);
                (col.beta, Some((col, b)))
            }
            RidgeSeed::ScaledCoefficients(b) => {
                if b.len() != 1 || !b[0].is_finite() {
                    return Err(ScriptingCompileError::NonFinite("ridge beta VJP adjoint"));
                }
                (Wide::from_f64(b[0]) * phi[self.pivot] / self.norm, None)
            }
        };
        let mut dx = Vec::with_capacity(phi.len());
        let mut dy = Vec::with_capacity(phi.len());
        for (i, &x) in phi.iter().enumerate() {
            let by = v * x;
            let db = projected
                .as_ref()
                .map_or(-by, |(col, b)| col.residual(phi, b, i));
            dx.push((db * self.beta + self.residual(phi, y, i) * v).to_f64());
            dy.push(by.to_f64());
        }
        checked_pullback(dx, dy)
    }
}

impl<T: Real> RidgeFit<T> {
    fn fitted(&self, phi: &[T], y: &[T], row: usize, ridge: f64) -> T {
        let k = self.beta.len();
        if ridge == 0. && y.len() == k {
            // After the rank check, the in-sample projector is the identity.
            return y[row];
        }
        if let Some(col) = &self.column {
            let scaled = (phi[row] / phi[col.pivot]) * self.beta[0];
            return (scaled - scaled.val()) * self.response_scale
                + (col.beta * phi[row].val()).to_f64();
        }
        let mut value = T::zero();
        for j in 0..k {
            let x = phi[row * k + j];
            let u = if self.scales[j] == 1. {
                x
            } else {
                x / self.scales[j]
            };
            value += u * self.beta[j];
        }
        if self.response_scale == 1. {
            value
        } else {
            value * self.response_scale
        }
    }
}

impl RidgeFit<f64> {
    pub(crate) fn coefficients(&self) -> Result<Vec<f64>, ScriptingCompileError> {
        if let Some(col) = &self.column {
            let b = col.beta.to_f64();
            return b
                .is_finite()
                .then(|| vec![b])
                .ok_or(ScriptingCompileError::NonFinite("regression solution"));
        }
        self.beta
            .iter()
            .zip(&self.scales)
            .map(|(&b, &s)| {
                let b = if s == self.response_scale {
                    b
                } else {
                    let ratio = Wide::from_f64(self.response_scale) / Wide::from_f64(s);
                    ql_ad::sum_products(&[(ratio, [b])])
                };
                b.all_lanes_finite()
                    .then_some(b)
                    .ok_or(ScriptingCompileError::NonFinite("regression solution"))
            })
            .collect()
    }
}

// A small positive Gram determinant can come entirely from roundoff.
// Test rank on the original columns by pivoted Gram-Schmidt. Keep this
// primal-only check independent of the fit and its AD tape.
fn check_design_rank<T: Real>(
    phi: &[T],
    scales: &[f64],
    n: usize,
) -> Result<(), ScriptingCompileError> {
    let k = scales.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut q = Vec::<f64>::new();
    q.try_reserve_exact(phi.len())
        .map_err(|_| ScriptingCompileError::InvalidInput("ridge matrix too large".into()))?;
    for (j, scale) in scales.iter().enumerate() {
        q.extend(phi.chunks_exact(k).map(|row| row[j].val() / scale));
    }
    let mut cols: Vec<_> = q.chunks_exact_mut(n).collect();
    for col in &mut cols {
        let length = dot(col, col).sqrt();
        for x in col.iter_mut() {
            *x /= length;
        }
    }
    while !cols.is_empty() {
        let mut largest = 0.;
        let mut pivot = 0;
        for (i, col) in cols.iter().enumerate() {
            let norm = dot(col, col);
            if norm > largest {
                largest = norm;
                pivot = i;
            }
        }
        if largest <= f64::EPSILON * k as f64 {
            return Err(ScriptingCompileError::SingularRegression);
        }
        let u = cols.swap_remove(pivot);
        for col in &mut cols {
            let projection = dot(col, u) / largest;
            for (x, y) in col.iter_mut().zip(u.iter()) {
                *x -= projection * y;
            }
        }
    }
    Ok(())
}

pub(crate) fn fit_ridge<T: Real>(
    phi: &[T],
    y: &[T],
    n_rows: usize,
    k: usize,
    ridge: f64,
) -> Result<RidgeFit<T>, ScriptingCompileError> {
    if n_rows == 0
        || k == 0
        || n_rows.checked_mul(k) != Some(phi.len())
        || y.len() != n_rows
        || !finite_nonnegative(ridge)
    {
        return Err(ScriptingCompileError::InvalidInput(
            "ridge dimensions".into(),
        ));
    }
    if phi.iter().chain(y).any(|p| !p.all_lanes_finite()) {
        return Err(ScriptingCompileError::NonFinite("regression input"));
    }
    if ridge == 0. && k > n_rows {
        return Err(ScriptingCompileError::SingularRegression);
    }
    let peak = y.iter().fold(0_f64, |m, v| m.max(v.val().abs()));
    let response_scale = regression_scale(peak, n_rows);
    if k == 1 && ridge == 0. {
        let p = (1..n_rows).fold(0, |p, i| {
            if phi[i].val().abs() > phi[p].val().abs() {
                i
            } else {
                p
            }
        });
        if phi[p].val() == 0. {
            return Err(ScriptingCompileError::SingularRegression);
        }
        let col = Column::fit(phi, y, p);
        // Keep active variables in relative units: rescaling every entry of
        // a constant column cannot move (or differentiate) the fit.
        let mut norm = T::zero();
        let mut dot = T::zero();
        for (&x, &t) in phi.iter().zip(y) {
            let u = x / phi[p];
            norm += u * u;
            dot += u * (t / response_scale);
        }
        let scaled = dot / norm;
        let beta = (scaled - scaled.val()) + (col.beta * phi[p].val() / response_scale).to_f64();
        if !beta.all_lanes_finite() {
            return Err(ScriptingCompileError::NonFinite("regression solution"));
        }
        return Ok(RidgeFit {
            factor: Vec::new(),
            beta: vec![beta],
            scales: vec![phi[p].val()],
            column: Some(col),
            response_scale,
        });
    }
    let too_large = || ScriptingCompileError::InvalidInput("ridge matrix too large".into());
    let len = k.checked_mul(k).ok_or_else(too_large)?;
    let mut factor = Vec::new();
    factor.try_reserve_exact(len).map_err(|_| too_large())?;
    factor.resize(len, T::zero());
    // Leave headroom for all accepted pivots and sums of squares.
    let mut scales = vec![ridge.sqrt(); k];
    for row in phi.chunks_exact(k) {
        for (scale, value) in scales.iter_mut().zip(row) {
            *scale = scale.max(value.val().abs());
        }
    }
    for scale in &mut scales {
        *scale = regression_scale(*scale, n_rows);
    }
    let mut rhs = vec![T::zero(); k];
    let mut scaled = vec![T::zero(); k];
    for (row, &target) in phi.chunks_exact(k).zip(y) {
        let target = if response_scale == 1. {
            target
        } else {
            target / response_scale
        };
        for i in 0..k {
            scaled[i] = if scales[i] == 1. {
                row[i]
            } else {
                row[i] / scales[i]
            };
            rhs[i] += scaled[i] * target;
            for j in 0..=i {
                factor[i * k + j] += scaled[i] * scaled[j];
            }
        }
    }
    for i in 0..k {
        factor[i * k + i] += T::from_f64(ridge / scales[i] / scales[i]);
    }

    // Factor X'X + λD⁻² as L U with U = diag(pivots) Lᵀ. Store L below
    // the diagonal and U on and above it. Keeping the original pivots
    // avoids a square root and two rounded divisions at an exercise tie.
    let mut normalized_det = 1.;
    for i in 0..k {
        for j in 0..=i {
            let mut s = factor[i * k + j];
            for m in 0..j {
                s -= factor[i * k + m] * factor[m * k + j];
            }
            factor[i * k + j] = if i == j {
                // Compare the residual to this column's original squared norm.
                let original = factor[i * k + i].val();
                let tol = f64::EPSILON * k as f64 * original;
                if !s.all_lanes_finite() || s.val() <= tol {
                    return Err(ScriptingCompileError::SingularRegression);
                }
                normalized_det *= s.val() / original;
                s
            } else {
                factor[j * k + i] = s;
                s / factor[j * k + j]
            };
        }
    }
    // Product of relative pivots = determinant of the normalized Gram
    // matrix. An earlier small pivot can amplify errors in later ones.
    let uncertain = (8. * f64::EPSILON) * (n_rows as f64 + k as f64) * (k as f64).powi(2);
    if ridge == 0. && normalized_det <= uncertain {
        check_design_rank(phi, &scales, n_rows)?;
    }
    let beta = solve_ridge_factor(&factor, rhs)?;
    Ok(RidgeFit {
        factor,
        beta,
        scales,
        column: None,
        response_scale,
    })
}

/// Deterministic ridge least-squares solve. `phi` is row-major `n_rows × k`.
pub fn ridge_regression(
    phi: &[f64],
    y: &[f64],
    n_rows: usize,
    k: usize,
    ridge: f64,
) -> Result<Vec<f64>, ScriptingCompileError> {
    fit_ridge(phi, y, n_rows, k, ridge)?.coefficients()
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
    if bar_fitted.len() != n_rows {
        return Err(ScriptingCompileError::InvalidInput(
            "regression VJP dimensions".into(),
        ));
    }
    if bar_fitted.iter().any(|v| !v.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("regression VJP adjoint"));
    }
    let fit = fit_ridge(phi, y, n_rows, k, ridge)?;
    if ridge == 0. && n_rows == k {
        return Ok((vec![0.; phi.len()], bar_fitted.to_vec()));
    }
    fit.pullback(phi, y, RidgeSeed::Fitted(bar_fitted))
}

pub(crate) enum RidgeSeed<'a> {
    Fitted(&'a [f64]),
    ScaledCoefficients(&'a [f64]),
}

impl RidgeFit<f64> {
    /// Seed the coefficient pullback in the same basis as the cached factor.
    pub(crate) fn coefficient_seed(&self, j: usize, bar: f64, feature: f64) -> f64 {
        let scale = self.scales[j];
        if scale == 1. {
            return bar * feature;
        }
        let x = feature / scale;
        if x.is_normal() {
            bar * x
        } else {
            (Wide::from_f64(bar) * feature / scale).to_f64()
        }
    }

    pub(crate) fn pullback(
        &self,
        phi: &[f64],
        y: &[f64],
        seed: RidgeSeed<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>), ScriptingCompileError> {
        if let Some(col) = &self.column {
            return col.pullback(phi, y, seed);
        }
        let k = self.beta.len();
        let mut rhs = vec![0.; k];
        let (bar_fitted, unit) = match seed {
            RidgeSeed::Fitted(adj) => {
                let peak = adj.iter().fold(0_f64, |m, b| m.max(b.abs()));
                let unit = regression_scale(peak, y.len());
                for (row, &bar) in phi.chunks_exact(k).zip(adj) {
                    let b = bar / unit;
                    for i in 0..k {
                        rhs[i] += (row[i] / self.scales[i]) * b;
                    }
                }
                (Some(adj), unit)
            }
            RidgeSeed::ScaledCoefficients(adj) => {
                if adj.len() != k || adj.iter().any(|b| !b.is_finite()) {
                    return Err(ScriptingCompileError::NonFinite("ridge beta VJP adjoint"));
                }
                let peak = adj.iter().fold(0_f64, |m, b| m.max(b.abs()));
                let unit = regression_scale(peak, y.len());
                for (b, a) in rhs.iter_mut().zip(adj) {
                    *b = a / unit;
                }
                (None, unit)
            }
        };
        // v = (X'X + ridge D^-2)^-1 rhs. The same implicit derivative
        // applies to both seeds, with a direct X beta term for fitted values.
        let v = solve_ridge_factor(&self.factor, rhs)?;
        let mut bar_phi = vec![0.; phi.len()];
        let mut bar_y = vec![0.; y.len()];
        for (i, row) in phi.chunks_exact(k).enumerate() {
            let mut fitted = 0.;
            let mut phiv = 0.;
            for j in 0..k {
                let x = row[j] / self.scales[j];
                fitted += x * self.beta[j];
                phiv += x * v[j];
            }
            bar_y[i] = phiv * unit;
            let direct = bar_fitted.map_or(0., |bar| bar[i] / unit);
            let residual = y[i] / self.response_scale - fitted;
            for j in 0..k {
                let g = (direct - phiv) * self.beta[j] + residual * v[j];
                bar_phi[i * k + j] = if self.response_scale == self.scales[j] {
                    g * unit
                } else {
                    let scale =
                        Wide::from_f64(self.response_scale) / Wide::from_f64(self.scales[j]);
                    ql_ad::sum_products(&[(scale, [g, unit])])
                };
            }
        }
        checked_pullback(bar_phi, bar_y)
    }
}

fn checked_pullback(
    bar_phi: Vec<f64>,
    bar_y: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), ScriptingCompileError> {
    if bar_phi.iter().chain(&bar_y).any(|g| !g.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("regression VJP output"));
    }
    Ok((bar_phi, bar_y))
}

fn solve_ridge_factor<T: Real>(
    factor: &[T],
    mut x: Vec<T>,
) -> Result<Vec<T>, ScriptingCompileError> {
    let n = x.len();
    for i in 0..n {
        let mut s = x[i];
        for j in 0..i {
            s -= factor[i * n + j] * x[j];
        }
        x[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in i + 1..n {
            s -= factor[i * n + j] * x[j];
        }
        x[i] = s / factor[i * n + i];
        if !x[i].all_lanes_finite() {
            return Err(ScriptingCompileError::NonFinite("regression solution"));
        }
    }
    Ok(x)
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
    let (w, survive) = exercise_pair(intrinsic - continuation, half_width);
    (
        w * intrinsic + survive * continuation,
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
    if !finite_nonnegative(half_width) || !finite_nonnegative(ridge) {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC half_width and ridge must be finite and non-negative".into(),
        ));
    }
    if exercise_intrinsic.iter().any(|v| !v.is_finite()) {
        return Err(ScriptingCompileError::NonFinite("AMC intrinsic input"));
    }
    let fit = fit_ridge(basis_phi, continuation_realized, n_paths, n_basis, ridge)?;
    let beta = fit.coefficients()?;
    let mut fitted_continuation = Vec::with_capacity(n_paths);
    let mut exercise_weights = Vec::with_capacity(n_paths);
    let mut values = Vec::with_capacity(n_paths);
    let mut decisions = Vec::with_capacity(n_paths);
    for row in 0..n_paths {
        let fitted = fit.fitted(basis_phi, continuation_realized, row, ridge);
        let (w, survive) = exercise_pair(exercise_intrinsic[row] - fitted, half_width);
        let val = w * exercise_intrinsic[row] + survive * continuation_realized[row];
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
        || n_paths.checked_mul(n_basis) != Some(basis_phi.len())
        || bar_values.len() != n_paths
        || step.fitted_continuation.len() != n_paths
        || step.exercise_weights.len() != n_paths
    {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC VJP dimensions do not match step state".into(),
        ));
    }
    if !finite_nonnegative(half_width) || !finite_nonnegative(ridge) {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC half_width and ridge must be finite and non-negative".into(),
        ));
    }
    if exercise_intrinsic.iter().any(|v| !v.is_finite())
        || continuation_realized.iter().any(|v| !v.is_finite())
        || basis_phi.iter().any(|v| !v.is_finite())
        || bar_values.iter().any(|v| !v.is_finite())
        || step.fitted_continuation.iter().any(|v| !v.is_finite())
        || step.exercise_weights.iter().any(|v| !v.is_finite())
    {
        return Err(ScriptingCompileError::NonFinite("AMC VJP input"));
    }
    if step
        .exercise_weights
        .iter()
        .any(|w| !(0.0..=1.0).contains(w))
    {
        return Err(ScriptingCompileError::InvalidInput(
            "AMC exercise weight outside [0,1]".into(),
        ));
    }

    let survival = |i: usize| {
        let diff = exercise_intrinsic[i] - step.fitted_continuation[i];
        survival_weight(diff, half_width, step.exercise_weights[i])
    };

    match mode {
        AmcAadMode::FrozenPolicyDanskin => {
            let mut bar_intrinsic = Vec::with_capacity(n_paths);
            let mut bar_continuation = Vec::with_capacity(n_paths);
            for row in 0..n_paths {
                let w = step.exercise_weights[row];
                let bv = bar_values[row];
                bar_intrinsic.push(bv * w);
                bar_continuation.push(bv * survival(row));
            }
            if bar_intrinsic.iter().any(|v| !v.is_finite())
                || bar_continuation.iter().any(|v| !v.is_finite())
            {
                return Err(ScriptingCompileError::NonFinite("AMC Danskin adjoint"));
            }
            Ok(AmcStepAdjoints {
                bar_intrinsic,
                bar_continuation,
                bar_basis_phi: vec![0.0; basis_phi.len()],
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
                let bar_w = bv * (h - y);
                let boundary = if bar_w.is_normal() {
                    smooth_barrier_vjp(h - c_hat, half_width, bar_w)
                } else {
                    let slope = smooth_barrier_slope(h - c_hat, half_width);
                    if slope == 0. || bv == 0. || h == y {
                        0.
                    } else {
                        ((Wide::from_f64(h) - Wide::from_f64(y)) * bv * slope / half_width).to_f64()
                    }
                };
                bar_intrinsic.push(bv * w + boundary);
                bar_fitted.push(-boundary);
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
                bar_continuation.push(bar_values[row] * survival(row) + bar_y_reg[row]);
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

pub(crate) fn checked_simd_reduction(
    values: &[f64],
    normalize: impl Fn(f64) -> f64,
) -> Result<f64, ScriptingCompileError> {
    let total = normalize(simd_sum_f64(values));
    if total.is_finite() {
        return Ok(total);
    }
    // Keep lane order and shift only enough binary places to fit every term.
    let scale = values.len().next_power_of_two() as f64;
    let scaled: Vec<_> = values.iter().map(|x| x / scale).collect();
    let total = normalize(simd_sum_f64(&scaled)) * scale;
    if !total.is_finite() {
        return Err(ScriptingCompileError::NonFinite("SSA reduction"));
    }
    Ok(total)
}

fn slot_totals(rows: &[Vec<f64>]) -> Result<Vec<f64>, ScriptingCompileError> {
    rows.iter()
        .map(|g| checked_simd_reduction(g, std::convert::identity))
        .collect()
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
        let d_slots_total = slot_totals(&d_slots)?;
        let mean_value = checked_simd_reduction(&step.values, |sum| sum / n_paths as f64)?;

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
    if !finite_nonnegative(half_width) {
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
    let mut steps: Vec<AmcRegressionStep> = Vec::with_capacity(m - 1);
    let maturity = &intrinsics[m - 1];
    for k in (0..m - 1).rev() {
        let next_vals = steps.last().map_or(maturity, |step| &step.values);
        let step = amc_lsmc_step_forward(
            &intrinsics[k],
            next_vals,
            dates[k].basis_phi,
            dates[k].n_basis,
            ridge,
            half_width,
        )?;
        steps.push(step);
    }
    steps.reverse();

    let values = steps[0].values.clone();
    let mean_value = checked_simd_reduction(&values, |sum| sum / n_paths as f64)?;

    // Reverse sweep forward in time from date 0 to maturity m - 1.
    let mut bar_v = vec![1.0 / (n_paths as f64); n_paths];
    let mut d_slots_by_date = Vec::with_capacity(m);
    let mut d_slots_total_by_date = Vec::with_capacity(m);
    let mut d_basis_phi_by_date = Vec::with_capacity(m - 1);
    let mut d_intrinsic_by_date = Vec::with_capacity(m);

    for k in 0..m - 1 {
        let next_vals = steps.get(k + 1).map_or(maturity, |step| &step.values);
        let adj = amc_lsmc_step_vjp(
            &intrinsics[k],
            next_vals,
            dates[k].basis_phi,
            dates[k].n_basis,
            ridge,
            half_width,
            &steps[k],
            &bar_v,
            mode,
        )?;
        let (_h, d_slots) = dates[k]
            .script
            .eval_f64x8_aad_with_adjoints(dates[k].slot_slices, &adj.bar_intrinsic)?;
        d_slots_total_by_date.push(slot_totals(&d_slots)?);
        d_slots_by_date.push(d_slots);
        d_basis_phi_by_date.push(adj.bar_basis_phi);
        d_intrinsic_by_date.push(adj.bar_intrinsic);
        bar_v = adj.bar_continuation;
    }

    let (_h_mat, d_slots_mat) = dates[m - 1]
        .script
        .eval_f64x8_aad_with_adjoints(dates[m - 1].slot_slices, &bar_v)?;
    d_slots_total_by_date.push(slot_totals(&d_slots_mat)?);
    d_slots_by_date.push(d_slots_mat);
    d_intrinsic_by_date.push(bar_v);

    Ok(BermudanLsmcAadResult {
        values,
        mean_value,
        steps,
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
        if exercise_intrinsic.len() != n_paths || !finite_nonnegative(half_width) {
            return Err(
                ScriptingCompileError::InvalidInput("generic AMC LSMC dimensions".into()).into(),
            );
        }
        if exercise_intrinsic.iter().any(|v| !v.all_lanes_finite()) {
            return Err(ScriptingCompileError::NonFinite("generic AMC LSMC input").into());
        }
        let fit = fit_ridge(basis_phi, continuation_realized, n_paths, n_basis, ridge)?;
        let mut values = Vec::with_capacity(n_paths);
        for row in 0..n_paths {
            let fitted = fit.fitted(basis_phi, continuation_realized, row, ridge);
            let h = exercise_intrinsic[row];
            let y = continuation_realized[row];
            let (w, survive) = exercise_pair(h - fitted, half_width);
            let val = w * h + survive * y;
            if !fitted.all_lanes_finite() || !val.all_lanes_finite() {
                return Err(ScriptDomainError::CompileError(
                    ScriptingCompileError::NonFinite("generic AMC step value"),
                ));
            }
            values.push(val);
        }
        Ok(values)
    })
}
