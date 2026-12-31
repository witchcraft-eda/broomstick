//! Compiled / frozen expression graph replay for zero-allocation forward,
//! reverse-adjoint, SIMD-tangent [`DualBatch`], and SIMD-point evaluation.
//!
//! Record a scalar/vector expression graph **once** using [`GraphBuilder`] and
//! [`GraphVar`], compile it into a flat, cache-friendly opcode table
//! ([`CompiledTape<F>`] under `alloc`, or pure `#![no_std]` borrowed
//! [`CompiledTapeRef<'a, F>`]), and replay it repeatedly with **zero heap
//! allocations**:
//!
//! - [`CompiledTape::eval_into`] — forward primal evaluation.
//! - [`CompiledTape::eval_and_grad_into`] — fused forward + reverse adjoint sweep
//!   computing $\sum_k w_k \nabla_x f_k(x)$ in one forward + one backward pass.
//! - [`CompiledTape::eval_dual_batch_into`] — forward replay across `W`
//!   simultaneous [`DualBatch<F, W>`] tangent lanes (ideal for graph-colored
//!   sparse Jacobians and multi-seed sensitivities).
//! - [`CompiledTape::eval_batch_simd_into`] — lockstep evaluation of `W`
//!   independent input points in Structure-of-Arrays `[F; W]` SIMD lanes.
//!
//! Pure `#![no_std]` compatible (core replay & [`CompiledTapeRef`] require no
//! allocator) and `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use core::cell::RefCell;
#[cfg(feature = "alloc")]
use core::fmt;
#[cfg(feature = "alloc")]
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::smooth::{smooth_abs, smooth_clamp, smooth_exp_lim, smooth_max, smooth_min};
use broomstick_core::{Elementary, Float, Magnitude, Zero};

use crate::DualBatch;

/// Maximum number of nodes addressable by `u32` operand indices.
#[cfg(feature = "alloc")]
const MAX_COMPILED_NODES: usize = u32::MAX as usize;

/// Errors returned during expression graph construction, validation, or replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CompiledError {
    /// Input, output, weight, gradient, or workspace buffer length disagreed with the graph.
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Expected (or minimum required) length.
        expected: usize,
        /// Actual supplied length.
        actual: usize,
    },
    /// Graph instruction operand or output index violated DAG topological order or bounds.
    #[error("invalid compiled graph at node {node}: index {index} out of range (limit {limit})")]
    InvalidGraph {
        /// Instruction or output index where validation failed.
        node: usize,
        /// Offending operand/constant/input/output index.
        index: usize,
        /// Upper bound (exclusive) for valid indices at this site.
        limit: usize,
    },
    /// Graph node or constant pool exceeded `u32` addressability.
    #[error("compiled expression graph exceeded u32 index capacity")]
    CapacityExceeded,
}

/// Compact bytecode opcode for a single node in a compiled expression graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum OpCode {
    /// Load independent input `inputs[a]`.
    Input,
    /// Load constant pool entry `constants[a]`.
    Const,
    /// Addition `a + b`.
    Add,
    /// Subtraction `a - b`.
    Sub,
    /// Multiplication `a * b`.
    Mul,
    /// Division `a / b`.
    Div,
    /// Unary negation `-a`.
    Neg,
    /// Fused multiply-add `a * b + c`.
    MulAdd,
    /// Square root `sqrt(a)`.
    Sqrt,
    /// Multiplicative reciprocal `1 / a`.
    Recip,
    /// Natural exponential `exp(a)`.
    Exp,
    /// `exp(a) - 1`.
    ExpM1,
    /// Natural logarithm `ln(a)`.
    Ln,
    /// `ln(1 + a)`.
    Ln1p,
    /// Base-10 logarithm `log10(a)`.
    Log10,
    /// Sine `sin(a)`.
    Sin,
    /// Cosine `cos(a)`.
    Cos,
    /// Tangent `tan(a)`.
    Tan,
    /// Hyperbolic sine `sinh(a)`.
    Sinh,
    /// Hyperbolic cosine `cosh(a)`.
    Cosh,
    /// Hyperbolic tangent `tanh(a)`.
    Tanh,
    /// Principal inverse sine `asin(a)`.
    Asin,
    /// Principal inverse cosine `acos(a)`.
    Acos,
    /// Principal inverse tangent `atan(a)`.
    Atan,
    /// Four-quadrant inverse tangent `atan2(a, b)`.
    Atan2,
    /// Inverse hyperbolic sine `asinh(a)`.
    Asinh,
    /// Principal inverse hyperbolic cosine `acosh(a)`.
    Acosh,
    /// Principal inverse hyperbolic tangent `atanh(a)`.
    Atanh,
    /// Integer power `a.powi(b as i32)`.
    Powi,
    /// Real power `a.powf(b)`.
    Pow,
    /// Euclidean hypotenuse `hypot(a, b) = sqrt(a^2 + b^2)`.
    Hypot,
    /// Absolute value `|a|`.
    Abs,
    /// Round toward negative infinity `floor(a)` (zero derivative a.e.).
    Floor,
    /// Round toward positive infinity `ceil(a)` (zero derivative a.e.).
    Ceil,
    /// Round toward zero `trunc(a)` (zero derivative a.e.).
    Trunc,
    /// Round to nearest integer `round(a)` (zero derivative a.e.).
    Round,
    /// Sign function `signum(a)` (zero derivative a.e.).
    Signum,
    /// Minimum `min(a, b)`.
    Min,
    /// Maximum `max(a, b)`.
    Max,
    /// Panic-free clamp of `a` to `[b, c]`.
    Clamp,
    /// Branch selection: `if a > 0 { b } else { c }`.
    SelectGtZero,
    /// Branch selection: `if a >= 0 { b } else { c }`.
    SelectGeZero,
    /// $C^2$ overflow-capped exponential `smooth_exp_lim(a, constants[b])`.
    LimExp,
    /// Overflow-safe softplus `ln(1 + exp(a))`.
    Softplus,
    /// Overflow-safe logistic sigmoid `1 / (1 + exp(-a))`.
    Sigmoid,
    /// $C^\infty$ smooth absolute value `smooth_abs(a, constants[b])`.
    SmoothAbs,
    /// $C^\infty$ hyperbolic smooth maximum `smooth_max(a, b, constants[c])`.
    SmoothMax,
    /// $C^\infty$ hyperbolic smooth minimum `smooth_min(a, b, constants[c])`.
    SmoothMin,
    /// $C^\infty$ smooth clamp `smooth_clamp(a, constants[b], constants[b + 1], constants[b + 2])`.
    SmoothClamp,
}

/// Single flat 16-byte instruction in a compiled expression graph.
///
/// Operands `a`, `b`, `c` refer to earlier instruction indices unless specified
/// otherwise by [`OpCode`]:
/// - `Input` uses `a` as input index;
/// - `Const` uses `a` as constant pool index;
/// - `Powi` stores `exp as u32` in `b`;
/// - `LimExp` and `SmoothAbs` store their scalar constant pool index in `b`;
/// - `SmoothMax` and `SmoothMin` store their `eps` constant pool index in `c`;
/// - `SmoothClamp` stores the starting constant pool index `b` of the consecutive
///   triple `[lo, hi, eps]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Instruction {
    /// Operation code.
    pub op: OpCode,
    /// First operand index (or input / constant index).
    pub a: u32,
    /// Second operand index (or `i32` exponent bit pattern / constant pool index).
    pub b: u32,
    /// Third operand index (used by ternary ops and `SmoothMax`/`SmoothMin` `eps`).
    pub c: u32,
}

impl Instruction {
    /// Construct a new flat instruction.
    #[inline]
    #[must_use]
    pub const fn new(op: OpCode, a: u32, b: u32, c: u32) -> Self {
        Self { op, a, b, c }
    }
}

#[inline]
fn scalar_softplus<F: Float>(x: F) -> F {
    if x >= F::ZERO {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn scalar_sigmoid<F: Float>(x: F) -> F {
    if x >= F::ZERO {
        let e = (-x).exp();
        F::ONE / (F::ONE + e)
    } else {
        let e = x.exp();
        e / (F::ONE + e)
    }
}

#[inline]
fn scalar_sigmoid_deriv<F: Float>(x: F) -> F {
    let e = (-x.abs()).exp();
    let inv = F::ONE / (F::ONE + e);

    e * inv * inv
}

#[inline]
fn scalar_clamp<F: Float>(x: F, lo: F, hi: F) -> F {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
fn smooth_max_weights<F: Float>(a: F, b: F, eps: F) -> (F, F) {
    let ae = eps.abs();
    let d = a - b;

    if d.is_nan() || ae.is_nan() {
        return (F::NAN, F::NAN);
    }

    if ae == F::ZERO {
        return if d >= F::ZERO {
            (F::ONE, F::ZERO)
        } else {
            (F::ZERO, F::ONE)
        };
    }

    let r = smooth_abs(d, ae);
    let denom = r + d.abs();

    if r == F::ZERO || denom == F::ZERO {
        let half = F::from_f64(0.5);
        return (half, half);
    }

    let small_w = (F::from_f64(0.5) * (ae / r)) * (ae / denom);
    let big_w = F::ONE - small_w;

    if d >= F::ZERO {
        (big_w, small_w)
    } else {
        (small_w, big_w)
    }
}

fn validate_graph(
    num_inputs: usize,
    instructions: &[Instruction],
    n_const: usize,
    outputs: &[u32],
) -> Result<(), CompiledError> {
    let n_nodes = instructions.len();

    for (i, &inst) in instructions.iter().enumerate() {
        let a = inst.a as usize;
        let b = inst.b as usize;
        let c = inst.c as usize;

        match inst.op {
            OpCode::Input => {
                if a >= num_inputs {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: num_inputs,
                    });
                }
            }
            OpCode::Const => {
                if a >= n_const {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: n_const,
                    });
                }
            }
            OpCode::Neg
            | OpCode::Sqrt
            | OpCode::Recip
            | OpCode::Exp
            | OpCode::ExpM1
            | OpCode::Ln
            | OpCode::Ln1p
            | OpCode::Log10
            | OpCode::Sin
            | OpCode::Cos
            | OpCode::Tan
            | OpCode::Sinh
            | OpCode::Cosh
            | OpCode::Tanh
            | OpCode::Asin
            | OpCode::Acos
            | OpCode::Atan
            | OpCode::Asinh
            | OpCode::Acosh
            | OpCode::Atanh
            | OpCode::Powi
            | OpCode::Abs
            | OpCode::Floor
            | OpCode::Ceil
            | OpCode::Trunc
            | OpCode::Round
            | OpCode::Signum
            | OpCode::Softplus
            | OpCode::Sigmoid => {
                if a >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: i,
                    });
                }
            }
            OpCode::LimExp | OpCode::SmoothAbs => {
                if a >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: i,
                    });
                }

                if b >= n_const {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: b,
                        limit: n_const,
                    });
                }
            }
            OpCode::SmoothClamp => {
                if a >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: i,
                    });
                }

                if b.checked_add(2).is_none_or(|end| end >= n_const) {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: b.saturating_add(2),
                        limit: n_const,
                    });
                }
            }
            OpCode::Add
            | OpCode::Sub
            | OpCode::Mul
            | OpCode::Div
            | OpCode::Pow
            | OpCode::Hypot
            | OpCode::Atan2
            | OpCode::Min
            | OpCode::Max => {
                if a >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: i,
                    });
                }

                if b >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: b,
                        limit: i,
                    });
                }
            }
            OpCode::SmoothMax | OpCode::SmoothMin => {
                if a >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: i,
                    });
                }

                if b >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: b,
                        limit: i,
                    });
                }

                if c >= n_const {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: c,
                        limit: n_const,
                    });
                }
            }
            OpCode::MulAdd | OpCode::Clamp | OpCode::SelectGtZero | OpCode::SelectGeZero => {
                if a >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: a,
                        limit: i,
                    });
                }

                if b >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: b,
                        limit: i,
                    });
                }

                if c >= i {
                    return Err(CompiledError::InvalidGraph {
                        node: i,
                        index: c,
                        limit: i,
                    });
                }
            }
        }
    }

    for (k, &out_idx) in outputs.iter().enumerate() {
        let idx = out_idx as usize;

        if idx >= n_nodes {
            return Err(CompiledError::InvalidGraph {
                node: k,
                index: idx,
                limit: n_nodes,
            });
        }
    }

    Ok(())
}

/// Borrowed pure-`#![no_std]` view of a validated compiled expression graph.
///
/// Guarantees panic-free, zero-allocation forward, reverse-adjoint,
/// [`DualBatch`], and SIMD-lane replay against caller-owned scratch slices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompiledTapeRef<'a, F> {
    num_inputs: usize,
    instructions: &'a [Instruction],
    constants: &'a [F],
    outputs: &'a [u32],
}

impl<'a, F: Float> CompiledTapeRef<'a, F> {
    /// Validate and construct a borrowed [`CompiledTapeRef`] from static or
    /// caller-owned instruction, constant, and output-index slices.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::InvalidGraph`] if any operand, constant, input,
    /// or output index is out of bounds or violates DAG topological order.
    pub fn new(
        num_inputs: usize,
        instructions: &'a [Instruction],
        constants: &'a [F],
        outputs: &'a [u32],
    ) -> Result<Self, CompiledError> {
        validate_graph(num_inputs, instructions, constants.len(), outputs)?;

        Ok(Self {
            num_inputs,
            instructions,
            constants,
            outputs,
        })
    }

    /// Number of independent scalar inputs expected by this graph.
    #[inline]
    #[must_use]
    pub const fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Number of outputs produced by this graph.
    #[inline]
    #[must_use]
    pub const fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Total number of flat instructions (required minimum scratch length).
    #[inline]
    #[must_use]
    pub const fn num_nodes(&self) -> usize {
        self.instructions.len()
    }

    /// Borrow the flat instruction slice.
    #[inline]
    #[must_use]
    pub const fn instructions(&self) -> &'a [Instruction] {
        self.instructions
    }

    /// Borrow the constant pool slice.
    #[inline]
    #[must_use]
    pub const fn constants(&self) -> &'a [F] {
        self.constants
    }

    /// Borrow the output node-index slice.
    #[inline]
    #[must_use]
    pub const fn outputs(&self) -> &'a [u32] {
        self.outputs
    }

    #[inline]
    fn eval_forward_core(&self, inputs: &[F], values: &mut [F]) {
        let constants = self.constants;

        for (i, &inst) in self.instructions.iter().enumerate() {
            let a = inst.a as usize;
            let b = inst.b as usize;
            let c = inst.c as usize;

            values[i] = match inst.op {
                OpCode::Input => inputs[a],
                OpCode::Const => constants[a],
                OpCode::Add => values[a] + values[b],
                OpCode::Sub => values[a] - values[b],
                OpCode::Mul => values[a] * values[b],
                OpCode::Div => values[a] / values[b],
                OpCode::Neg => -values[a],
                OpCode::MulAdd => values[a].mul_add(values[b], values[c]),
                OpCode::Sqrt => values[a].sqrt(),
                OpCode::Recip => F::ONE / values[a],
                OpCode::Exp => values[a].exp(),
                OpCode::ExpM1 => values[a].exp_m1(),
                OpCode::Ln => values[a].ln(),
                OpCode::Ln1p => values[a].ln_1p(),
                OpCode::Log10 => values[a].log10(),
                OpCode::Sin => values[a].sin(),
                OpCode::Cos => values[a].cos(),
                OpCode::Tan => values[a].tan(),
                OpCode::Sinh => values[a].sinh(),
                OpCode::Cosh => values[a].cosh(),
                OpCode::Tanh => values[a].tanh(),
                OpCode::Asin => values[a].asin(),
                OpCode::Acos => values[a].acos(),
                OpCode::Atan => values[a].atan(),
                OpCode::Atan2 => values[a].atan2(values[b]),
                OpCode::Asinh => values[a].asinh(),
                OpCode::Acosh => values[a].acosh(),
                OpCode::Atanh => values[a].atanh(),
                OpCode::Powi => Elementary::powi(values[a], inst.b as i32),
                OpCode::Pow => Elementary::powf(values[a], values[b]),
                OpCode::Hypot => values[a].hypot(values[b]),
                OpCode::Abs => Magnitude::abs(values[a]),
                OpCode::Floor => values[a].floor(),
                OpCode::Ceil => values[a].ceil(),
                OpCode::Trunc => values[a].trunc(),
                OpCode::Round => values[a].round(),
                OpCode::Signum => values[a].signum(),
                OpCode::Min => {
                    let va = values[a];
                    let vb = values[b];
                    if va <= vb { va } else { vb }
                }
                OpCode::Max => {
                    let va = values[a];
                    let vb = values[b];
                    if va >= vb { va } else { vb }
                }
                OpCode::Clamp => scalar_clamp(values[a], values[b], values[c]),
                OpCode::SelectGtZero => {
                    if values[a] > F::ZERO {
                        values[b]
                    } else {
                        values[c]
                    }
                }
                OpCode::SelectGeZero => {
                    if values[a] >= F::ZERO {
                        values[b]
                    } else {
                        values[c]
                    }
                }
                OpCode::LimExp => smooth_exp_lim(values[a], constants[b]),
                OpCode::Softplus => scalar_softplus(values[a]),
                OpCode::Sigmoid => scalar_sigmoid(values[a]),
                OpCode::SmoothAbs => smooth_abs(values[a], constants[b]),
                OpCode::SmoothMax => smooth_max(values[a], values[b], constants[c]),
                OpCode::SmoothMin => smooth_min(values[a], values[b], constants[c]),
                OpCode::SmoothClamp => {
                    smooth_clamp(values[a], constants[b], constants[b + 1], constants[b + 2])
                }
            };
        }
    }

    /// Pure `#![no_std]` forward-only primal evaluation into `outputs` using
    /// caller-owned `values_scratch` (`len >= self.num_nodes()`), with zero
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if any slice has an invalid length.
    pub fn eval_with_scratch(
        &self,
        inputs: &[F],
        outputs: &mut [F],
        values_scratch: &mut [F],
    ) -> Result<(), CompiledError> {
        if inputs.len() != self.num_inputs {
            return Err(CompiledError::LengthMismatch {
                expected: self.num_inputs,
                actual: inputs.len(),
            });
        }

        if outputs.len() != self.outputs.len() {
            return Err(CompiledError::LengthMismatch {
                expected: self.outputs.len(),
                actual: outputs.len(),
            });
        }

        let n_nodes = self.instructions.len();

        if values_scratch.len() < n_nodes {
            return Err(CompiledError::LengthMismatch {
                expected: n_nodes,
                actual: values_scratch.len(),
            });
        }

        let values = &mut values_scratch[..n_nodes];
        self.eval_forward_core(inputs, values);

        for (dst, &out_idx) in outputs.iter_mut().zip(self.outputs) {
            *dst = values[out_idx as usize];
        }

        Ok(())
    }

    /// Pure `#![no_std]` fused forward + reverse-adjoint replay computing both
    /// primal `outputs` and the weighted gradient
    /// `grad_inputs = Σ_k out_weights[k] * ∇f_k(inputs)` in one forward and one
    /// backward pass with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if any input, output, weight,
    /// gradient, or scratch slice has an invalid length.
    pub fn eval_and_grad_with_scratch(
        &self,
        inputs: &[F],
        out_weights: &[F],
        outputs: &mut [F],
        grad_inputs: &mut [F],
        values_scratch: &mut [F],
        adjoints_scratch: &mut [F],
    ) -> Result<(), CompiledError> {
        if inputs.len() != self.num_inputs {
            return Err(CompiledError::LengthMismatch {
                expected: self.num_inputs,
                actual: inputs.len(),
            });
        }

        if out_weights.len() != self.outputs.len() {
            return Err(CompiledError::LengthMismatch {
                expected: self.outputs.len(),
                actual: out_weights.len(),
            });
        }

        if outputs.len() != self.outputs.len() {
            return Err(CompiledError::LengthMismatch {
                expected: self.outputs.len(),
                actual: outputs.len(),
            });
        }

        if grad_inputs.len() != self.num_inputs {
            return Err(CompiledError::LengthMismatch {
                expected: self.num_inputs,
                actual: grad_inputs.len(),
            });
        }

        let n_nodes = self.instructions.len();

        if values_scratch.len() < n_nodes {
            return Err(CompiledError::LengthMismatch {
                expected: n_nodes,
                actual: values_scratch.len(),
            });
        }

        if adjoints_scratch.len() < n_nodes {
            return Err(CompiledError::LengthMismatch {
                expected: n_nodes,
                actual: adjoints_scratch.len(),
            });
        }

        let values = &mut values_scratch[..n_nodes];
        self.eval_forward_core(inputs, values);

        for (dst, &out_idx) in outputs.iter_mut().zip(self.outputs) {
            *dst = values[out_idx as usize];
        }

        let adj = &mut adjoints_scratch[..n_nodes];
        adj.fill(F::ZERO);
        grad_inputs.fill(F::ZERO);

        for (&out_idx, &w) in self.outputs.iter().zip(out_weights) {
            adj[out_idx as usize] += w;
        }

        let constants = self.constants;

        for i in (0..n_nodes).rev() {
            let g = adj[i];

            if g == F::ZERO {
                continue;
            }

            let inst = self.instructions[i];
            let a = inst.a as usize;
            let b = inst.b as usize;
            let c = inst.c as usize;

            match inst.op {
                OpCode::Input => {
                    grad_inputs[a] += g;
                }
                OpCode::Const => {}
                OpCode::Add => {
                    adj[a] += g;
                    adj[b] += g;
                }
                OpCode::Sub => {
                    adj[a] += g;
                    adj[b] -= g;
                }
                OpCode::Mul => {
                    adj[a] += g * values[b];
                    adj[b] += g * values[a];
                }
                OpCode::Div => {
                    let inv_b = F::ONE / values[b];
                    adj[a] += g * inv_b;
                    adj[b] -= g * values[i] * inv_b;
                }
                OpCode::Neg => {
                    adj[a] -= g;
                }
                OpCode::MulAdd => {
                    adj[a] += g * values[b];
                    adj[b] += g * values[a];
                    adj[c] += g;
                }
                OpCode::Sqrt => {
                    adj[a] += g / (values[i] + values[i]);
                }
                OpCode::Recip => {
                    let r = values[i];
                    adj[a] -= g * (r * r);
                }
                OpCode::Exp => {
                    adj[a] += g * values[i];
                }
                OpCode::ExpM1 => {
                    adj[a] += g * (values[i] + F::ONE);
                }
                OpCode::Ln => {
                    adj[a] += g / values[a];
                }
                OpCode::Ln1p => {
                    adj[a] += g / (F::ONE + values[a]);
                }
                OpCode::Log10 => {
                    adj[a] += g / (values[a] * F::LN_10);
                }
                OpCode::Sin => {
                    adj[a] += g * values[a].cos();
                }
                OpCode::Cos => {
                    adj[a] -= g * values[a].sin();
                }
                OpCode::Tan => {
                    let t = values[i];
                    adj[a] += g * (F::ONE + t * t);
                }
                OpCode::Sinh => {
                    adj[a] += g * values[a].cosh();
                }
                OpCode::Cosh => {
                    adj[a] += g * values[a].sinh();
                }
                OpCode::Tanh => {
                    let t = values[i];
                    adj[a] += g * (F::ONE - t * t);
                }
                OpCode::Asin => {
                    let va = values[a];
                    adj[a] += g / ((F::ONE - va) * (F::ONE + va)).sqrt();
                }
                OpCode::Acos => {
                    let va = values[a];
                    adj[a] -= g / ((F::ONE - va) * (F::ONE + va)).sqrt();
                }
                OpCode::Atan => {
                    let h = F::ONE.hypot(values[a]);
                    adj[a] += (g / h) / h;
                }
                OpCode::Atan2 => {
                    let va = values[a];
                    let vb = values[b];
                    let inv_h = F::ONE / vb.hypot(va);

                    adj[a] += g * ((vb * inv_h) * inv_h);
                    adj[b] -= g * ((va * inv_h) * inv_h);
                }
                OpCode::Asinh => {
                    adj[a] += g / F::ONE.hypot(values[a]);
                }
                OpCode::Acosh => {
                    let va = values[a];
                    let denom = (va - F::ONE).sqrt() * (va + F::ONE).sqrt();
                    adj[a] += g / denom;
                }
                OpCode::Atanh => {
                    let va = values[a];
                    adj[a] += g / ((F::ONE - va) * (F::ONE + va));
                }
                OpCode::Powi => {
                    let exp = inst.b as i32;

                    match exp {
                        0 => {}
                        1 => {
                            adj[a] += g;
                        }
                        2 => {
                            adj[a] += g * (values[a] + values[a]);
                        }
                        -1 => {
                            let r = values[i];
                            adj[a] -= g * (r * r);
                        }
                        n if n > 0 => {
                            let factor =
                                F::from_f64(f64::from(n)) * Elementary::powi(values[a], n - 1);
                            adj[a] += g * factor;
                        }
                        n => {
                            let factor = F::from_f64(f64::from(n)) * (values[i] / values[a]);
                            adj[a] += g * factor;
                        }
                    }
                }
                OpCode::Pow => {
                    let va = values[a];
                    let vb = values[b];
                    let vi = values[i];

                    if vb != F::ZERO {
                        adj[a] += g * vb * Elementary::powf(va, vb - F::ONE);
                    }

                    if !(vi == F::ZERO && vb > F::ZERO) {
                        adj[b] += g * vi * va.ln();
                    }
                }
                OpCode::Hypot => {
                    let h = values[i];

                    if h != F::ZERO {
                        let inv_h = F::ONE / h;
                        adj[a] += g * (values[a] * inv_h);
                        adj[b] += g * (values[b] * inv_h);
                    }
                }
                OpCode::Abs => {
                    let va = values[a];

                    if va > F::ZERO {
                        adj[a] += g;
                    } else if va < F::ZERO {
                        adj[a] -= g;
                    } else if va.is_nan() {
                        adj[a] = F::NAN;
                    }
                }
                OpCode::Floor | OpCode::Ceil | OpCode::Trunc | OpCode::Round | OpCode::Signum => {}
                OpCode::Min => {
                    if values[a] <= values[b] {
                        adj[a] += g;
                    } else {
                        adj[b] += g;
                    }
                }
                OpCode::Max => {
                    if values[a] >= values[b] {
                        adj[a] += g;
                    } else {
                        adj[b] += g;
                    }
                }
                OpCode::Clamp => {
                    let va = values[a];

                    if va < values[b] {
                        adj[b] += g;
                    } else if va > values[c] {
                        adj[c] += g;
                    } else {
                        adj[a] += g;
                    }
                }
                OpCode::SelectGtZero => {
                    if values[a] > F::ZERO {
                        adj[b] += g;
                    } else {
                        adj[c] += g;
                    }
                }
                OpCode::SelectGeZero => {
                    if values[a] >= F::ZERO {
                        adj[b] += g;
                    } else {
                        adj[c] += g;
                    }
                }
                OpCode::LimExp => {
                    let va = values[a];
                    let xm = constants[b];

                    if va <= xm {
                        adj[a] += g * values[i];
                    } else {
                        let inv_p = F::ONE / (F::ONE + (va - xm));
                        let deriv =
                            xm.exp() * (F::from_f64(1.5) - F::from_f64(0.5) * inv_p * inv_p);
                        adj[a] += g * deriv;
                    }
                }
                OpCode::Softplus => {
                    adj[a] += g * scalar_sigmoid(values[a]);
                }
                OpCode::Sigmoid => {
                    adj[a] += g * scalar_sigmoid_deriv(values[a]);
                }
                OpCode::SmoothAbs => {
                    let r = values[i];

                    if r > F::ZERO {
                        adj[a] += g * (values[a] / r);
                    } else if r.is_nan() {
                        adj[a] = F::NAN;
                    }
                }
                OpCode::SmoothMax => {
                    let (w_a, w_b) = smooth_max_weights(values[a], values[b], constants[c]);
                    adj[a] += g * w_a;
                    adj[b] += g * w_b;
                }
                OpCode::SmoothMin => {
                    let (w_max_a, w_max_b) = smooth_max_weights(values[a], values[b], constants[c]);
                    adj[a] += g * w_max_b;
                    adj[b] += g * w_max_a;
                }
                OpCode::SmoothClamp => {
                    let va = values[a];
                    let lo = constants[b];
                    let hi = constants[b + 1];
                    let eps = constants[b + 2];

                    let m = smooth_max(va, lo, eps);
                    let (w_x, _) = smooth_max_weights(va, lo, eps);
                    let (_, w_m) = smooth_max_weights(m, hi, eps);

                    adj[a] += g * (w_x * w_m);
                }
            }
        }

        Ok(())
    }

    /// Pure `#![no_std]` forward replay across `W` simultaneous [`DualBatch<F, W>`]
    /// SIMD tangent lanes using caller-owned `values_scratch`, with **zero heap
    /// allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if any slice has an invalid length.
    pub fn eval_dual_batch_with_scratch<const W: usize>(
        &self,
        inputs: &[DualBatch<F, W>],
        outputs: &mut [DualBatch<F, W>],
        values_scratch: &mut [DualBatch<F, W>],
    ) -> Result<(), CompiledError> {
        if inputs.len() != self.num_inputs {
            return Err(CompiledError::LengthMismatch {
                expected: self.num_inputs,
                actual: inputs.len(),
            });
        }

        if outputs.len() != self.outputs.len() {
            return Err(CompiledError::LengthMismatch {
                expected: self.outputs.len(),
                actual: outputs.len(),
            });
        }

        let n_nodes = self.instructions.len();

        if values_scratch.len() < n_nodes {
            return Err(CompiledError::LengthMismatch {
                expected: n_nodes,
                actual: values_scratch.len(),
            });
        }

        let values = &mut values_scratch[..n_nodes];
        let constants = self.constants;

        for (i, &inst) in self.instructions.iter().enumerate() {
            let a = inst.a as usize;
            let b = inst.b as usize;
            let c = inst.c as usize;

            values[i] = match inst.op {
                OpCode::Input => inputs[a],
                OpCode::Const => DualBatch::constant(constants[a]),
                OpCode::Add => values[a] + values[b],
                OpCode::Sub => values[a] - values[b],
                OpCode::Mul => values[a] * values[b],
                OpCode::Div => values[a] / values[b],
                OpCode::Neg => -values[a],
                OpCode::MulAdd => values[a].mul_add(values[b], values[c]),
                OpCode::Sqrt => values[a].sqrt(),
                OpCode::Recip => values[a].recip(),
                OpCode::Exp => values[a].exp(),
                OpCode::ExpM1 => values[a].exp_m1(),
                OpCode::Ln => values[a].ln(),
                OpCode::Ln1p => values[a].ln_1p(),
                OpCode::Log10 => values[a].log10(),
                OpCode::Sin => values[a].sin(),
                OpCode::Cos => values[a].cos(),
                OpCode::Tan => values[a].tan(),
                OpCode::Sinh => values[a].sinh(),
                OpCode::Cosh => values[a].cosh(),
                OpCode::Tanh => values[a].tanh(),
                OpCode::Asin => values[a].asin(),
                OpCode::Acos => values[a].acos(),
                OpCode::Atan => values[a].atan(),
                OpCode::Atan2 => values[a].atan2(values[b]),
                OpCode::Asinh => values[a].asinh(),
                OpCode::Acosh => values[a].acosh(),
                OpCode::Atanh => values[a].atanh(),
                OpCode::Powi => values[a].powi(inst.b as i32),
                OpCode::Pow => values[a].powf(values[b]),
                OpCode::Hypot => values[a].hypot(values[b]),
                OpCode::Abs => {
                    let va = values[a];

                    if va.value > F::ZERO {
                        va
                    } else if va.value < F::ZERO {
                        -va
                    } else if va.value == F::ZERO {
                        DualBatch::ZERO
                    } else {
                        DualBatch::new(F::NAN, [F::NAN; W])
                    }
                }
                OpCode::Floor => DualBatch::constant(values[a].value.floor()),
                OpCode::Ceil => DualBatch::constant(values[a].value.ceil()),
                OpCode::Trunc => DualBatch::constant(values[a].value.trunc()),
                OpCode::Round => DualBatch::constant(values[a].value.round()),
                OpCode::Signum => DualBatch::constant(values[a].value.signum()),
                OpCode::Min => {
                    let va = values[a];
                    let vb = values[b];
                    if va.value <= vb.value { va } else { vb }
                }
                OpCode::Max => {
                    let va = values[a];
                    let vb = values[b];
                    if va.value >= vb.value { va } else { vb }
                }
                OpCode::Clamp => {
                    let va = values[a];
                    let vb = values[b];
                    let vc = values[c];

                    if va.value < vb.value {
                        vb
                    } else if va.value > vc.value {
                        vc
                    } else {
                        va
                    }
                }
                OpCode::SelectGtZero => {
                    if values[a].value > F::ZERO {
                        values[b]
                    } else {
                        values[c]
                    }
                }
                OpCode::SelectGeZero => {
                    if values[a].value >= F::ZERO {
                        values[b]
                    } else {
                        values[c]
                    }
                }
                OpCode::LimExp => smooth_exp_lim(values[a], constants[b]),
                OpCode::Softplus => {
                    let va = values[a];
                    let val = scalar_softplus(va.value);
                    let deriv = scalar_sigmoid(va.value);
                    let mut tangents = [F::ZERO; W];

                    for k in 0..W {
                        tangents[k] = va.tangents[k] * deriv;
                    }

                    DualBatch::new(val, tangents)
                }
                OpCode::Sigmoid => {
                    let va = values[a];
                    let val = scalar_sigmoid(va.value);
                    let deriv = scalar_sigmoid_deriv(va.value);
                    let mut tangents = [F::ZERO; W];

                    for k in 0..W {
                        tangents[k] = va.tangents[k] * deriv;
                    }

                    DualBatch::new(val, tangents)
                }
                OpCode::SmoothAbs => smooth_abs(values[a], constants[b]),
                OpCode::SmoothMax => smooth_max(values[a], values[b], constants[c]),
                OpCode::SmoothMin => smooth_min(values[a], values[b], constants[c]),
                OpCode::SmoothClamp => smooth_clamp(
                    values[a],
                    DualBatch::constant(constants[b]),
                    DualBatch::constant(constants[b + 1]),
                    constants[b + 2],
                ),
            };
        }

        for (dst, &out_idx) in outputs.iter_mut().zip(self.outputs) {
            *dst = values[out_idx as usize];
        }

        Ok(())
    }

    /// Pure `#![no_std]` lockstep evaluation of `W` independent input points in
    /// Structure-of-Arrays `[F; W]` fixed-width SIMD lanes using caller-owned
    /// `values_scratch`, with **zero heap allocations**.
    ///
    /// `input_lanes[j][k]` holds input variable `j` for point `k`, and
    /// `output_lanes[r][k]` receives output `r` for point `k`.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if any slice has an invalid length.
    pub fn eval_batch_simd_with_scratch<const W: usize>(
        &self,
        input_lanes: &[[F; W]],
        output_lanes: &mut [[F; W]],
        values_scratch: &mut [[F; W]],
    ) -> Result<(), CompiledError> {
        if input_lanes.len() != self.num_inputs {
            return Err(CompiledError::LengthMismatch {
                expected: self.num_inputs,
                actual: input_lanes.len(),
            });
        }

        if output_lanes.len() != self.outputs.len() {
            return Err(CompiledError::LengthMismatch {
                expected: self.outputs.len(),
                actual: output_lanes.len(),
            });
        }

        let n_nodes = self.instructions.len();

        if values_scratch.len() < n_nodes {
            return Err(CompiledError::LengthMismatch {
                expected: n_nodes,
                actual: values_scratch.len(),
            });
        }

        let values = &mut values_scratch[..n_nodes];
        let constants = self.constants;

        for (i, &inst) in self.instructions.iter().enumerate() {
            let a = inst.a as usize;
            let b = inst.b as usize;
            let c = inst.c as usize;

            let out = match inst.op {
                OpCode::Input => input_lanes[a],
                OpCode::Const => [constants[a]; W],
                OpCode::Add => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k] + vb[k];
                    }

                    r
                }
                OpCode::Sub => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k] - vb[k];
                    }

                    r
                }
                OpCode::Mul => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k] * vb[k];
                    }

                    r
                }
                OpCode::Div => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k] / vb[k];
                    }

                    r
                }
                OpCode::Neg => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = -va[k];
                    }

                    r
                }
                OpCode::MulAdd => {
                    let va = values[a];
                    let vb = values[b];
                    let vc = values[c];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].mul_add(vb[k], vc[k]);
                    }

                    r
                }
                OpCode::Sqrt => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].sqrt();
                    }

                    r
                }
                OpCode::Recip => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = F::ONE / va[k];
                    }

                    r
                }
                OpCode::Exp => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].exp();
                    }

                    r
                }
                OpCode::ExpM1 => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].exp_m1();
                    }

                    r
                }
                OpCode::Ln => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].ln();
                    }

                    r
                }
                OpCode::Ln1p => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].ln_1p();
                    }

                    r
                }
                OpCode::Log10 => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].log10();
                    }

                    r
                }
                OpCode::Sin => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].sin();
                    }

                    r
                }
                OpCode::Cos => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].cos();
                    }

                    r
                }
                OpCode::Tan => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].tan();
                    }

                    r
                }
                OpCode::Sinh => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].sinh();
                    }

                    r
                }
                OpCode::Cosh => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].cosh();
                    }

                    r
                }
                OpCode::Tanh => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].tanh();
                    }

                    r
                }
                OpCode::Asin => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].asin();
                    }

                    r
                }
                OpCode::Acos => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].acos();
                    }

                    r
                }
                OpCode::Atan => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].atan();
                    }

                    r
                }
                OpCode::Atan2 => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].atan2(vb[k]);
                    }

                    r
                }
                OpCode::Asinh => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].asinh();
                    }

                    r
                }
                OpCode::Acosh => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].acosh();
                    }

                    r
                }
                OpCode::Atanh => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].atanh();
                    }

                    r
                }
                OpCode::Powi => {
                    let va = values[a];
                    let exp = inst.b as i32;
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = Elementary::powi(va[k], exp);
                    }

                    r
                }
                OpCode::Pow => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = Elementary::powf(va[k], vb[k]);
                    }

                    r
                }
                OpCode::Hypot => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].hypot(vb[k]);
                    }

                    r
                }
                OpCode::Abs => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = Magnitude::abs(va[k]);
                    }

                    r
                }
                OpCode::Floor => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].floor();
                    }

                    r
                }
                OpCode::Ceil => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].ceil();
                    }

                    r
                }
                OpCode::Trunc => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].trunc();
                    }

                    r
                }
                OpCode::Round => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].round();
                    }

                    r
                }
                OpCode::Signum => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = va[k].signum();
                    }

                    r
                }
                OpCode::Min => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = if va[k] <= vb[k] { va[k] } else { vb[k] };
                    }

                    r
                }
                OpCode::Max => {
                    let va = values[a];
                    let vb = values[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = if va[k] >= vb[k] { va[k] } else { vb[k] };
                    }

                    r
                }
                OpCode::Clamp => {
                    let va = values[a];
                    let vb = values[b];
                    let vc = values[c];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = scalar_clamp(va[k], vb[k], vc[k]);
                    }

                    r
                }
                OpCode::SelectGtZero => {
                    let vc = values[a];
                    let vp = values[b];
                    let vn = values[c];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = if vc[k] > F::ZERO { vp[k] } else { vn[k] };
                    }

                    r
                }
                OpCode::SelectGeZero => {
                    let vc = values[a];
                    let vp = values[b];
                    let vn = values[c];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = if vc[k] >= F::ZERO { vp[k] } else { vn[k] };
                    }

                    r
                }
                OpCode::LimExp => {
                    let va = values[a];
                    let xm = constants[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = smooth_exp_lim(va[k], xm);
                    }

                    r
                }
                OpCode::Softplus => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = scalar_softplus(va[k]);
                    }

                    r
                }
                OpCode::Sigmoid => {
                    let va = values[a];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = scalar_sigmoid(va[k]);
                    }

                    r
                }
                OpCode::SmoothAbs => {
                    let va = values[a];
                    let eps = constants[b];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = smooth_abs(va[k], eps);
                    }

                    r
                }
                OpCode::SmoothMax => {
                    let va = values[a];
                    let vb = values[b];
                    let eps = constants[c];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = smooth_max(va[k], vb[k], eps);
                    }

                    r
                }
                OpCode::SmoothMin => {
                    let va = values[a];
                    let vb = values[b];
                    let eps = constants[c];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = smooth_min(va[k], vb[k], eps);
                    }

                    r
                }
                OpCode::SmoothClamp => {
                    let va = values[a];
                    let lo = constants[b];
                    let hi = constants[b + 1];
                    let eps = constants[b + 2];
                    let mut r = [F::ZERO; W];

                    for k in 0..W {
                        r[k] = smooth_clamp(va[k], lo, hi, eps);
                    }

                    r
                }
            };

            values[i] = out;
        }

        for (dst, &out_idx) in output_lanes.iter_mut().zip(self.outputs) {
            *dst = values[out_idx as usize];
        }

        Ok(())
    }
}

#[cfg(feature = "alloc")]
struct BuilderState<F> {
    num_inputs: usize,
    instructions: Vec<Instruction>,
    constants: Vec<F>,
    overflowed: bool,
}

/// Lightweight graph recorder that traces symbolic operations on [`GraphVar`]s
/// into a flat bytecode table, then freezes them into an immutable [`CompiledTape`].
#[cfg(feature = "alloc")]
pub struct GraphBuilder<F> {
    state: RefCell<BuilderState<F>>,
}

#[cfg(feature = "alloc")]
impl<F: Float> Default for GraphBuilder<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl<F: Float> GraphBuilder<F> {
    /// Create a new empty graph builder.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: RefCell::new(BuilderState {
                num_inputs: 0,
                instructions: Vec::new(),
                constants: Vec::new(),
                overflowed: false,
            }),
        }
    }

    /// Create a graph builder with pre-allocated instruction and constant capacities.
    #[inline]
    #[must_use]
    pub fn with_capacity(node_capacity: usize, const_capacity: usize) -> Self {
        Self {
            state: RefCell::new(BuilderState {
                num_inputs: 0,
                instructions: Vec::with_capacity(node_capacity),
                constants: Vec::with_capacity(const_capacity),
                overflowed: false,
            }),
        }
    }

    #[inline]
    fn push_inst(&self, op: OpCode, a: u32, b: u32, c: u32) -> GraphVar<'_, F> {
        let mut st = self.state.borrow_mut();
        let id = st.instructions.len();

        if id >= MAX_COMPILED_NODES {
            st.overflowed = true;

            return GraphVar {
                id: 0,
                builder: self,
            };
        }

        st.instructions.push(Instruction::new(op, a, b, c));

        GraphVar {
            id: id as u32,
            builder: self,
        }
    }

    #[inline]
    fn push_const_pool(&self, value: F) -> u32 {
        let mut st = self.state.borrow_mut();
        let idx = st.constants.len();

        if idx >= MAX_COMPILED_NODES {
            st.overflowed = true;
            return 0;
        }

        st.constants.push(value);
        idx as u32
    }

    #[inline]
    fn push_const_triple(&self, c0: F, c1: F, c2: F) -> u32 {
        let mut st = self.state.borrow_mut();
        let idx = st.constants.len();

        if idx
            .checked_add(2)
            .is_none_or(|end| end >= MAX_COMPILED_NODES)
        {
            st.overflowed = true;
            return 0;
        }

        st.constants.push(c0);
        st.constants.push(c1);
        st.constants.push(c2);
        idx as u32
    }

    /// Declare the next scalar input variable (assigned sequential input index `0, 1, ...`).
    #[inline]
    #[must_use]
    pub fn input(&self) -> GraphVar<'_, F> {
        let input_idx = {
            let mut st = self.state.borrow_mut();
            let idx = st.num_inputs;

            if idx >= MAX_COMPILED_NODES {
                st.overflowed = true;
                0
            } else {
                st.num_inputs = idx + 1;
                idx as u32
            }
        };

        self.push_inst(OpCode::Input, input_idx, 0, 0)
    }

    /// Declare `n` sequential scalar input variables.
    #[must_use]
    pub fn inputs(&self, n: usize) -> Vec<GraphVar<'_, F>> {
        let mut vars = Vec::with_capacity(n);

        for _ in 0..n {
            vars.push(self.input());
        }

        vars
    }

    /// Embed a scalar constant into the graph's constant pool.
    #[inline]
    #[must_use]
    pub fn constant(&self, value: F) -> GraphVar<'_, F> {
        let cidx = self.push_const_pool(value);
        self.push_inst(OpCode::Const, cidx, 0, 0)
    }

    /// Conditional selection `if cond > 0 { pos } else { neg }`.
    #[inline]
    #[must_use]
    pub fn select_gt_zero<'b>(
        &'b self,
        cond: GraphVar<'b, F>,
        pos: GraphVar<'b, F>,
        neg: GraphVar<'b, F>,
    ) -> GraphVar<'b, F> {
        debug_assert!(core::ptr::eq(self, cond.builder));
        debug_assert!(core::ptr::eq(self, pos.builder));
        debug_assert!(core::ptr::eq(self, neg.builder));

        self.push_inst(OpCode::SelectGtZero, cond.id, pos.id, neg.id)
    }

    /// Conditional selection `if cond >= 0 { pos } else { neg }`.
    #[inline]
    #[must_use]
    pub fn select_ge_zero<'b>(
        &'b self,
        cond: GraphVar<'b, F>,
        pos: GraphVar<'b, F>,
        neg: GraphVar<'b, F>,
    ) -> GraphVar<'b, F> {
        debug_assert!(core::ptr::eq(self, cond.builder));
        debug_assert!(core::ptr::eq(self, pos.builder));
        debug_assert!(core::ptr::eq(self, neg.builder));

        self.push_inst(OpCode::SelectGeZero, cond.id, pos.id, neg.id)
    }

    /// Symbolic selection `if lhs > rhs { if_true } else { if_false }`.
    #[inline]
    #[must_use]
    pub fn select_gt<'b>(
        &'b self,
        lhs: GraphVar<'b, F>,
        rhs: GraphVar<'b, F>,
        if_true: GraphVar<'b, F>,
        if_false: GraphVar<'b, F>,
    ) -> GraphVar<'b, F> {
        self.select_gt_zero(lhs - rhs, if_true, if_false)
    }

    /// Symbolic selection `if lhs >= rhs { if_true } else { if_false }`.
    #[inline]
    #[must_use]
    pub fn select_ge<'b>(
        &'b self,
        lhs: GraphVar<'b, F>,
        rhs: GraphVar<'b, F>,
        if_true: GraphVar<'b, F>,
        if_false: GraphVar<'b, F>,
    ) -> GraphVar<'b, F> {
        self.select_ge_zero(lhs - rhs, if_true, if_false)
    }

    /// Symbolic selection `if lhs < rhs { if_true } else { if_false }`.
    #[inline]
    #[must_use]
    pub fn select_lt<'b>(
        &'b self,
        lhs: GraphVar<'b, F>,
        rhs: GraphVar<'b, F>,
        if_true: GraphVar<'b, F>,
        if_false: GraphVar<'b, F>,
    ) -> GraphVar<'b, F> {
        self.select_gt_zero(rhs - lhs, if_true, if_false)
    }

    /// Symbolic selection `if lhs <= rhs { if_true } else { if_false }`.
    #[inline]
    #[must_use]
    pub fn select_le<'b>(
        &'b self,
        lhs: GraphVar<'b, F>,
        rhs: GraphVar<'b, F>,
        if_true: GraphVar<'b, F>,
        if_false: GraphVar<'b, F>,
    ) -> GraphVar<'b, F> {
        self.select_ge_zero(rhs - lhs, if_true, if_false)
    }

    /// Freeze the recorded graph into an immutable [`CompiledTape<F>`] with the
    /// specified output nodes.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::CapacityExceeded`] if the graph exceeded `u32`
    /// node/constant addressability, or [`CompiledError::InvalidGraph`] if any
    /// output variable does not belong to this builder.
    pub fn compile(&self, outputs: &[GraphVar<'_, F>]) -> Result<CompiledTape<F>, CompiledError> {
        let st = self.state.borrow();

        if st.overflowed {
            return Err(CompiledError::CapacityExceeded);
        }

        let n_nodes = st.instructions.len();
        let mut out_ids = Vec::with_capacity(outputs.len());

        for (k, &v) in outputs.iter().enumerate() {
            if !core::ptr::eq(self, v.builder) || (v.id as usize) >= n_nodes {
                return Err(CompiledError::InvalidGraph {
                    node: k,
                    index: v.id as usize,
                    limit: n_nodes,
                });
            }

            out_ids.push(v.id);
        }

        let tape = CompiledTape {
            num_inputs: st.num_inputs,
            instructions: st.instructions.clone(),
            constants: st.constants.clone(),
            outputs: out_ids,
        };

        // Sanity-validate topological invariants before returning.
        CompiledTapeRef::new(
            tape.num_inputs,
            &tape.instructions,
            &tape.constants,
            &tape.outputs,
        )?;

        Ok(tape)
    }
}

/// Symbolic variable handle recorded inside a [`GraphBuilder`].
///
/// Lightweight (`Copy`), supporting standard arithmetic operators and elementary
/// + smooth operations.
#[cfg(feature = "alloc")]
pub struct GraphVar<'b, F> {
    id: u32,
    builder: &'b GraphBuilder<F>,
}

#[cfg(feature = "alloc")]
impl<F> Copy for GraphVar<'_, F> {}

#[cfg(feature = "alloc")]
impl<F> Clone for GraphVar<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "alloc")]
impl<F> fmt::Debug for GraphVar<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphVar").field("id", &self.id).finish()
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> GraphVar<'b, F> {
    /// Node index inside the owning [`GraphBuilder`].
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.id as usize
    }

    /// Fused multiply-add `self * a + b`.
    #[inline]
    #[must_use]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, a.builder));
        debug_assert!(core::ptr::eq(self.builder, b.builder));

        self.builder.push_inst(OpCode::MulAdd, self.id, a.id, b.id)
    }

    /// Square root `sqrt(self)`.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        self.builder.push_inst(OpCode::Sqrt, self.id, 0, 0)
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    #[must_use]
    pub fn recip(self) -> Self {
        self.builder.push_inst(OpCode::Recip, self.id, 0, 0)
    }

    /// Natural exponential `exp(self)`.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        self.builder.push_inst(OpCode::Exp, self.id, 0, 0)
    }

    /// `exp(self) - 1`.
    #[inline]
    #[must_use]
    pub fn exp_m1(self) -> Self {
        self.builder.push_inst(OpCode::ExpM1, self.id, 0, 0)
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Self {
        self.builder.push_inst(OpCode::Ln, self.id, 0, 0)
    }

    /// `ln(1 + self)`.
    #[inline]
    #[must_use]
    pub fn ln_1p(self) -> Self {
        self.builder.push_inst(OpCode::Ln1p, self.id, 0, 0)
    }

    /// Base-10 logarithm `log10(self)`.
    #[inline]
    #[must_use]
    pub fn log10(self) -> Self {
        self.builder.push_inst(OpCode::Log10, self.id, 0, 0)
    }

    /// Sine `sin(self)`.
    #[inline]
    #[must_use]
    pub fn sin(self) -> Self {
        self.builder.push_inst(OpCode::Sin, self.id, 0, 0)
    }

    /// Cosine `cos(self)`.
    #[inline]
    #[must_use]
    pub fn cos(self) -> Self {
        self.builder.push_inst(OpCode::Cos, self.id, 0, 0)
    }

    /// Tangent `tan(self)`.
    #[inline]
    #[must_use]
    pub fn tan(self) -> Self {
        self.builder.push_inst(OpCode::Tan, self.id, 0, 0)
    }

    /// Hyperbolic sine `sinh(self)`.
    #[inline]
    #[must_use]
    pub fn sinh(self) -> Self {
        self.builder.push_inst(OpCode::Sinh, self.id, 0, 0)
    }

    /// Hyperbolic cosine `cosh(self)`.
    #[inline]
    #[must_use]
    pub fn cosh(self) -> Self {
        self.builder.push_inst(OpCode::Cosh, self.id, 0, 0)
    }

    /// Hyperbolic tangent `tanh(self)`.
    #[inline]
    #[must_use]
    pub fn tanh(self) -> Self {
        self.builder.push_inst(OpCode::Tanh, self.id, 0, 0)
    }

    /// Principal inverse sine `asin(self)`.
    #[inline]
    #[must_use]
    pub fn asin(self) -> Self {
        self.builder.push_inst(OpCode::Asin, self.id, 0, 0)
    }

    /// Principal inverse cosine `acos(self)`.
    #[inline]
    #[must_use]
    pub fn acos(self) -> Self {
        self.builder.push_inst(OpCode::Acos, self.id, 0, 0)
    }

    /// Principal inverse tangent `atan(self)`.
    #[inline]
    #[must_use]
    pub fn atan(self) -> Self {
        self.builder.push_inst(OpCode::Atan, self.id, 0, 0)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    #[must_use]
    pub fn atan2(self, x: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, x.builder));
        self.builder.push_inst(OpCode::Atan2, self.id, x.id, 0)
    }

    /// Inverse hyperbolic sine `asinh(self)`.
    #[inline]
    #[must_use]
    pub fn asinh(self) -> Self {
        self.builder.push_inst(OpCode::Asinh, self.id, 0, 0)
    }

    /// Principal inverse hyperbolic cosine `acosh(self)`.
    #[inline]
    #[must_use]
    pub fn acosh(self) -> Self {
        self.builder.push_inst(OpCode::Acosh, self.id, 0, 0)
    }

    /// Principal inverse hyperbolic tangent `atanh(self)`.
    #[inline]
    #[must_use]
    pub fn atanh(self) -> Self {
        self.builder.push_inst(OpCode::Atanh, self.id, 0, 0)
    }

    /// Integer power `self^exp`.
    #[inline]
    #[must_use]
    pub fn powi(self, exp: i32) -> Self {
        self.builder.push_inst(OpCode::Powi, self.id, exp as u32, 0)
    }

    /// General real power `self^exp`.
    #[inline]
    #[must_use]
    pub fn powf(self, exp: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, exp.builder));
        self.builder.push_inst(OpCode::Pow, self.id, exp.id, 0)
    }

    /// Euclidean hypotenuse `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    #[must_use]
    pub fn hypot(self, other: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, other.builder));
        self.builder.push_inst(OpCode::Hypot, self.id, other.id, 0)
    }

    /// Absolute value `|self|`.
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        self.builder.push_inst(OpCode::Abs, self.id, 0, 0)
    }

    /// Round toward negative infinity `floor(self)`.
    #[inline]
    #[must_use]
    pub fn floor(self) -> Self {
        self.builder.push_inst(OpCode::Floor, self.id, 0, 0)
    }

    /// Round toward positive infinity `ceil(self)`.
    #[inline]
    #[must_use]
    pub fn ceil(self) -> Self {
        self.builder.push_inst(OpCode::Ceil, self.id, 0, 0)
    }

    /// Round toward zero `trunc(self)`.
    #[inline]
    #[must_use]
    pub fn trunc(self) -> Self {
        self.builder.push_inst(OpCode::Trunc, self.id, 0, 0)
    }

    /// Round to nearest integer, breaking ties away from zero `round(self)`.
    #[inline]
    #[must_use]
    pub fn round(self) -> Self {
        self.builder.push_inst(OpCode::Round, self.id, 0, 0)
    }

    /// Sign function `signum(self)`.
    #[inline]
    #[must_use]
    pub fn signum(self) -> Self {
        self.builder.push_inst(OpCode::Signum, self.id, 0, 0)
    }

    /// Minimum `min(self, other)`.
    #[inline]
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, other.builder));
        self.builder.push_inst(OpCode::Min, self.id, other.id, 0)
    }

    /// Maximum `max(self, other)`.
    #[inline]
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, other.builder));
        self.builder.push_inst(OpCode::Max, self.id, other.id, 0)
    }

    /// Panic-free clamp of `self` to `[lo, hi]`.
    #[inline]
    #[must_use]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, lo.builder));
        debug_assert!(core::ptr::eq(self.builder, hi.builder));
        self.builder.push_inst(OpCode::Clamp, self.id, lo.id, hi.id)
    }

    /// Branch selection: returns `pos` when `self > 0`, otherwise `neg`.
    #[inline]
    #[must_use]
    pub fn select_gt_zero(self, pos: Self, neg: Self) -> Self {
        self.builder.select_gt_zero(self, pos, neg)
    }

    /// Branch selection: returns `pos` when `self >= 0`, otherwise `neg`.
    #[inline]
    #[must_use]
    pub fn select_ge_zero(self, pos: Self, neg: Self) -> Self {
        self.builder.select_ge_zero(self, pos, neg)
    }

    /// Symbolic selection: returns `if_true` when `self > rhs`, otherwise `if_false`.
    #[inline]
    #[must_use]
    pub fn select_gt(self, rhs: Self, if_true: Self, if_false: Self) -> Self {
        self.builder.select_gt(self, rhs, if_true, if_false)
    }

    /// Symbolic selection: returns `if_true` when `self >= rhs`, otherwise `if_false`.
    #[inline]
    #[must_use]
    pub fn select_ge(self, rhs: Self, if_true: Self, if_false: Self) -> Self {
        self.builder.select_ge(self, rhs, if_true, if_false)
    }

    /// Symbolic selection: returns `if_true` when `self < rhs`, otherwise `if_false`.
    #[inline]
    #[must_use]
    pub fn select_lt(self, rhs: Self, if_true: Self, if_false: Self) -> Self {
        self.builder.select_lt(self, rhs, if_true, if_false)
    }

    /// Symbolic selection: returns `if_true` when `self <= rhs`, otherwise `if_false`.
    #[inline]
    #[must_use]
    pub fn select_le(self, rhs: Self, if_true: Self, if_false: Self) -> Self {
        self.builder.select_le(self, rhs, if_true, if_false)
    }

    /// $C^2$ overflow-capped exponential `smooth_exp_lim(self, x_max)`.
    #[inline]
    #[must_use]
    pub fn limexp(self, x_max: F) -> Self {
        let cidx = self.builder.push_const_pool(x_max);
        self.builder.push_inst(OpCode::LimExp, self.id, cidx, 0)
    }

    /// Overflow-safe smooth softplus `ln(1 + exp(self))`.
    #[inline]
    #[must_use]
    pub fn softplus(self) -> Self {
        self.builder.push_inst(OpCode::Softplus, self.id, 0, 0)
    }

    /// Overflow-safe logistic sigmoid `1 / (1 + exp(-self))`.
    #[inline]
    #[must_use]
    pub fn sigmoid(self) -> Self {
        self.builder.push_inst(OpCode::Sigmoid, self.id, 0, 0)
    }

    /// $C^\infty$ smooth absolute value `sqrt(self^2 + eps^2)`.
    #[inline]
    #[must_use]
    pub fn smooth_abs(self, eps: F) -> Self {
        let cidx = self.builder.push_const_pool(eps);
        self.builder.push_inst(OpCode::SmoothAbs, self.id, cidx, 0)
    }

    /// $C^\infty$ hyperbolic smooth maximum `smooth_max(self, other, eps)`.
    #[inline]
    #[must_use]
    pub fn smooth_max(self, other: Self, eps: F) -> Self {
        debug_assert!(core::ptr::eq(self.builder, other.builder));
        let cidx = self.builder.push_const_pool(eps);
        self.builder
            .push_inst(OpCode::SmoothMax, self.id, other.id, cidx)
    }

    /// $C^\infty$ hyperbolic smooth minimum `smooth_min(self, other, eps)`.
    #[inline]
    #[must_use]
    pub fn smooth_min(self, other: Self, eps: F) -> Self {
        debug_assert!(core::ptr::eq(self.builder, other.builder));
        let cidx = self.builder.push_const_pool(eps);
        self.builder
            .push_inst(OpCode::SmoothMin, self.id, other.id, cidx)
    }

    /// $C^\infty$ smooth clamp of `self` to `[lo, hi]` with transition width `eps`,
    /// differentiating with respect to `self`, `lo`, and `hi`.
    #[inline]
    #[must_use]
    pub fn smooth_clamp(self, lo: Self, hi: Self, eps: F) -> Self {
        self.smooth_max(lo, eps).smooth_min(hi, eps)
    }

    /// Fused single-instruction $C^\infty$ smooth clamp of `self` to constant
    /// bounds `[lo, hi]` with transition width `eps`.
    #[inline]
    #[must_use]
    pub fn smooth_clamp_const(self, lo: F, hi: F, eps: F) -> Self {
        let cidx = self.builder.push_const_triple(lo, hi, eps);
        self.builder
            .push_inst(OpCode::SmoothClamp, self.id, cidx, 0)
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Neg for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.builder.push_inst(OpCode::Neg, self.id, 0, 0)
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Add for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, rhs.builder));
        self.builder.push_inst(OpCode::Add, self.id, rhs.id, 0)
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Sub for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, rhs.builder));
        self.builder.push_inst(OpCode::Sub, self.id, rhs.id, 0)
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Mul for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, rhs.builder));
        self.builder.push_inst(OpCode::Mul, self.id, rhs.id, 0)
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Div for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        debug_assert!(core::ptr::eq(self.builder, rhs.builder));
        self.builder.push_inst(OpCode::Div, self.id, rhs.id, 0)
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> AddAssign for GraphVar<'b, F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> SubAssign for GraphVar<'b, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> MulAssign for GraphVar<'b, F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> DivAssign for GraphVar<'b, F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Add<F> for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        let c = self.builder.constant(rhs);
        self + c
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Sub<F> for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        let c = self.builder.constant(rhs);
        self - c
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Mul<F> for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        let c = self.builder.constant(rhs);
        self * c
    }
}

#[cfg(feature = "alloc")]
impl<'b, F: Float> Div<F> for GraphVar<'b, F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        let c = self.builder.constant(rhs);
        self / c
    }
}

#[cfg(feature = "alloc")]
macro_rules! impl_left_scalar_graph {
    ($f:ty) => {
        impl<'b> Add<GraphVar<'b, $f>> for $f {
            type Output = GraphVar<'b, $f>;

            #[inline]
            fn add(self, rhs: GraphVar<'b, $f>) -> Self::Output {
                let c = rhs.builder.constant(self);
                c + rhs
            }
        }

        impl<'b> Sub<GraphVar<'b, $f>> for $f {
            type Output = GraphVar<'b, $f>;

            #[inline]
            fn sub(self, rhs: GraphVar<'b, $f>) -> Self::Output {
                let c = rhs.builder.constant(self);
                c - rhs
            }
        }

        impl<'b> Mul<GraphVar<'b, $f>> for $f {
            type Output = GraphVar<'b, $f>;

            #[inline]
            fn mul(self, rhs: GraphVar<'b, $f>) -> Self::Output {
                let c = rhs.builder.constant(self);
                c * rhs
            }
        }

        impl<'b> Div<GraphVar<'b, $f>> for $f {
            type Output = GraphVar<'b, $f>;

            #[inline]
            fn div(self, rhs: GraphVar<'b, $f>) -> Self::Output {
                let c = rhs.builder.constant(self);
                c / rhs
            }
        }
    };
}

#[cfg(feature = "alloc")]
impl_left_scalar_graph!(f32);
#[cfg(feature = "alloc")]
impl_left_scalar_graph!(f64);

/// Reusable pre-allocated workspace for zero-allocation scalar forward and
/// reverse-adjoint replay of a [`CompiledTape`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct CompiledWorkspace<F> {
    values: Vec<F>,
    adjoints: Vec<F>,
}

#[cfg(feature = "alloc")]
impl<F: Float> CompiledWorkspace<F> {
    /// Allocate workspace buffers sized for up to `num_nodes` instructions.
    #[must_use]
    pub fn new(num_nodes: usize) -> Self {
        Self {
            values: vec![F::ZERO; num_nodes],
            adjoints: vec![F::ZERO; num_nodes],
        }
    }

    /// Allocate a workspace sized precisely for `tape`.
    #[must_use]
    pub fn for_tape(tape: &CompiledTape<F>) -> Self {
        Self::new(tape.num_nodes())
    }

    fn ensure_len(&mut self, n: usize) {
        if self.values.len() < n {
            self.values.resize(n, F::ZERO);
        }

        if self.adjoints.len() < n {
            self.adjoints.resize(n, F::ZERO);
        }
    }
}

/// Reusable pre-allocated workspace for zero-allocation [`DualBatch<F, W>`]
/// forward replay of a [`CompiledTape`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct CompiledDualBatchWorkspace<F, const W: usize> {
    values: Vec<DualBatch<F, W>>,
}

#[cfg(feature = "alloc")]
impl<F: Float, const W: usize> CompiledDualBatchWorkspace<F, W> {
    /// Allocate workspace buffer sized for up to `num_nodes` instructions.
    #[must_use]
    pub fn new(num_nodes: usize) -> Self {
        Self {
            values: vec![DualBatch::ZERO; num_nodes],
        }
    }

    /// Allocate a workspace sized precisely for `tape`.
    #[must_use]
    pub fn for_tape(tape: &CompiledTape<F>) -> Self {
        Self::new(tape.num_nodes())
    }

    fn ensure_len(&mut self, n: usize) {
        if self.values.len() < n {
            self.values.resize(n, DualBatch::ZERO);
        }
    }
}

/// Reusable pre-allocated workspace for zero-allocation lockstep `[F; W]`
/// SIMD-point replay of a [`CompiledTape`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct CompiledBatchWorkspace<F, const W: usize> {
    values: Vec<[F; W]>,
}

#[cfg(feature = "alloc")]
impl<F: Float, const W: usize> CompiledBatchWorkspace<F, W> {
    /// Allocate workspace buffer sized for up to `num_nodes` instructions.
    #[must_use]
    pub fn new(num_nodes: usize) -> Self {
        Self {
            values: vec![[F::ZERO; W]; num_nodes],
        }
    }

    /// Allocate a workspace sized precisely for `tape`.
    #[must_use]
    pub fn for_tape(tape: &CompiledTape<F>) -> Self {
        Self::new(tape.num_nodes())
    }

    fn ensure_len(&mut self, n: usize) {
        if self.values.len() < n {
            self.values.resize(n, [F::ZERO; W]);
        }
    }
}

/// Frozen, immutable compiled expression graph ready for repeated zero-allocation
/// forward, reverse-adjoint, [`DualBatch`], and SIMD-point replay.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CompiledTape<F> {
    num_inputs: usize,
    instructions: Vec<Instruction>,
    constants: Vec<F>,
    outputs: Vec<u32>,
}

#[cfg(all(feature = "alloc", feature = "serde"))]
impl<'de, F: serde::Deserialize<'de>> serde::Deserialize<'de> for CompiledTape<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawCompiledTape<F> {
            num_inputs: usize,
            instructions: Vec<Instruction>,
            constants: Vec<F>,
            outputs: Vec<u32>,
        }

        let raw = RawCompiledTape::<F>::deserialize(deserializer)?;

        Self::from_parts(raw.num_inputs, raw.instructions, raw.constants, raw.outputs)
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<F> CompiledTape<F> {
    /// Validate and construct an owned [`CompiledTape`] from explicit graph
    /// components.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::InvalidGraph`] if any operand, constant, input,
    /// or output index is out of bounds or violates DAG topological order.
    pub fn from_parts(
        num_inputs: usize,
        instructions: Vec<Instruction>,
        constants: Vec<F>,
        outputs: Vec<u32>,
    ) -> Result<Self, CompiledError> {
        validate_graph(num_inputs, &instructions, constants.len(), &outputs)?;

        Ok(Self {
            num_inputs,
            instructions,
            constants,
            outputs,
        })
    }
}

#[cfg(feature = "alloc")]
impl<F: Float> CompiledTape<F> {
    /// Borrow as a `#![no_std]` [`CompiledTapeRef`].
    #[inline]
    #[must_use]
    pub fn as_ref(&self) -> CompiledTapeRef<'_, F> {
        CompiledTapeRef {
            num_inputs: self.num_inputs,
            instructions: &self.instructions,
            constants: &self.constants,
            outputs: &self.outputs,
        }
    }

    /// Number of independent inputs expected by this graph.
    #[inline]
    #[must_use]
    pub const fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Number of outputs produced by this graph.
    #[inline]
    #[must_use]
    pub fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Total number of compiled bytecode instructions.
    #[inline]
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.instructions.len()
    }

    /// Borrow the compiled flat instruction slice.
    #[inline]
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    /// Borrow the embedded constant pool.
    #[inline]
    #[must_use]
    pub fn constants(&self) -> &[F] {
        &self.constants
    }

    /// Borrow the output node indices.
    #[inline]
    #[must_use]
    pub fn outputs(&self) -> &[u32] {
        &self.outputs
    }

    /// Replay the frozen graph in forward-only mode with **zero heap allocations**
    /// once `ws` has capacity for `self.num_nodes()`.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if `inputs` or `outputs` has
    /// an unexpected length.
    pub fn eval_into(
        &self,
        inputs: &[F],
        outputs: &mut [F],
        ws: &mut CompiledWorkspace<F>,
    ) -> Result<(), CompiledError> {
        ws.ensure_len(self.instructions.len());
        self.as_ref()
            .eval_with_scratch(inputs, outputs, &mut ws.values)
    }

    /// Fused forward + reverse-adjoint replay computing both primal `outputs`
    /// and weighted gradient `grad_inputs = Σ_k out_weights[k] * ∇f_k(inputs)`
    /// in one forward + one backward pass with **zero heap allocations** on warm `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if any slice length disagrees.
    pub fn eval_and_grad_into(
        &self,
        inputs: &[F],
        out_weights: &[F],
        outputs: &mut [F],
        grad_inputs: &mut [F],
        ws: &mut CompiledWorkspace<F>,
    ) -> Result<(), CompiledError> {
        ws.ensure_len(self.instructions.len());

        self.as_ref().eval_and_grad_with_scratch(
            inputs,
            out_weights,
            outputs,
            grad_inputs,
            &mut ws.values,
            &mut ws.adjoints,
        )
    }

    /// Replay the frozen graph across `W` simultaneous [`DualBatch<F, W>`]
    /// SIMD tangent lanes with **zero heap allocations** on warm `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if `inputs` or `outputs` has
    /// an unexpected length.
    pub fn eval_dual_batch_into<const W: usize>(
        &self,
        inputs: &[DualBatch<F, W>],
        outputs: &mut [DualBatch<F, W>],
        ws: &mut CompiledDualBatchWorkspace<F, W>,
    ) -> Result<(), CompiledError> {
        ws.ensure_len(self.instructions.len());

        self.as_ref()
            .eval_dual_batch_with_scratch(inputs, outputs, &mut ws.values)
    }

    /// Replay the frozen graph in lockstep across `W` independent input points
    /// packed in `[F; W]` SIMD lanes with **zero heap allocations** on warm `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledError::LengthMismatch`] if `input_lanes` or `output_lanes`
    /// has an unexpected length.
    pub fn eval_batch_simd_into<const W: usize>(
        &self,
        input_lanes: &[[F; W]],
        output_lanes: &mut [[F; W]],
        ws: &mut CompiledBatchWorkspace<F, W>,
    ) -> Result<(), CompiledError> {
        ws.ensure_len(self.instructions.len());

        self.as_ref()
            .eval_batch_simd_with_scratch(input_lanes, output_lanes, &mut ws.values)
    }
}
