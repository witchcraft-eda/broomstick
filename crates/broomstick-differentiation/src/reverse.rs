//! Zero-allocation Wengert tape reverse-mode automatic differentiation (`ReverseTape`, `RevVar`).
//!
//! Supports both:
//! - Pure `#![no_std]` caller-scratch tapes via [`ReverseTape::from_scratch`] with
//!   zero heap allocations.
//! - Reusable heap-backed tapes via [`ReverseTape::with_capacity`] (under `alloc`)
//!   that perform zero heap allocations across warm [`ReverseTape::reset`] /
//!   [`ReverseTape::rewind`] cycles.
//!
//! Ideal for many-input, few-output sensitivities ($\nabla f: \mathbb{R}^n \to \mathbb{R}$
//! for large $n$) in a single backward sweep, with `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

use broomstick_core::Float;
use broomstick_core::special::{erf as core_erf, erfc as core_erfc};

/// Errors produced by reverse-mode tape execution and adjoint sweeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReverseError {
    /// A caller-scratch tape ran out of node slots during the forward pass.
    #[error("reverse AD scratch tape exceeded capacity ({capacity} nodes)")]
    CapacityExceeded {
        /// Fixed capacity of the scratch slice.
        capacity: usize,
    },
    /// Output or scratch buffer had insufficient or mismatched length.
    #[error("buffer length mismatch: expected at least {expected}, got {actual}")]
    LengthMismatch {
        /// Required length.
        expected: usize,
        /// Actual supplied length.
        actual: usize,
    },
    /// A variable index did not belong to the active tape length (e.g. after `reset` or `rewind`).
    #[error("reverse AD variable id {id} is out of bounds for tape length {len}")]
    InvalidVariable {
        /// Variable node index.
        id: usize,
        /// Active tape length.
        len: usize,
    },
}

/// Single elementary operation node stored on a Wengert reverse-mode tape.
///
/// Construct caller-owned stack scratch via `[TapeNode::empty(); N]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapeNode<F> {
    parents: [usize; 2],
    partials: [F; 2],
    arity: u8,
}

impl<F: Float> TapeNode<F> {
    /// Empty placeholder node for initializing caller-owned scratch slices.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            parents: [0, 0],
            partials: [F::ZERO, F::ZERO],
            arity: 0,
        }
    }
}

impl<F: Float> Default for TapeNode<F> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

/// Saved position on a [`ReverseTape`] enabling checkpointing and partial rewinding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapeCheckpoint {
    len: usize,
}

impl TapeCheckpoint {
    /// Number of recorded tape nodes at this checkpoint.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.len
    }

    /// Whether the tape was empty at this checkpoint.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

enum TapeStorage<'a, F> {
    Scratch {
        nodes: &'a mut [TapeNode<F>],
        len: usize,
        overflowed: bool,
    },
    #[cfg(feature = "alloc")]
    Owned(Vec<TapeNode<F>>),
}

impl<F: Float> TapeStorage<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Scratch { len, .. } => *len,
            #[cfg(feature = "alloc")]
            Self::Owned(v) => v.len(),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        match self {
            Self::Scratch { nodes, .. } => nodes.len(),
            #[cfg(feature = "alloc")]
            Self::Owned(v) => v.capacity(),
        }
    }

    #[inline]
    fn overflowed(&self) -> bool {
        match self {
            Self::Scratch { overflowed, .. } => *overflowed,
            #[cfg(feature = "alloc")]
            Self::Owned(_) => false,
        }
    }

    #[inline]
    fn nodes(&self) -> &[TapeNode<F>] {
        match self {
            Self::Scratch { nodes, len, .. } => &nodes[..*len],
            #[cfg(feature = "alloc")]
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, node: TapeNode<F>) -> usize {
        match self {
            Self::Scratch {
                nodes,
                len,
                overflowed,
            } => {
                if *len < nodes.len() {
                    let id = *len;
                    nodes[id] = node;
                    *len += 1;
                    id
                } else {
                    *overflowed = true;
                    0
                }
            }
            #[cfg(feature = "alloc")]
            Self::Owned(v) => {
                let id = v.len();
                v.push(node);
                id
            }
        }
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Scratch {
                len, overflowed, ..
            } => {
                if new_len <= *len {
                    *len = new_len;
                    *overflowed = false;
                }
            }
            #[cfg(feature = "alloc")]
            Self::Owned(v) => v.truncate(new_len),
        }
    }
}

/// Wengert tape recording scalar computational graphs for reverse-mode AD.
///
/// Use [`ReverseTape::from_scratch`] for pure `#![no_std]` zero-allocation
/// operation, or [`ReverseTape::with_capacity`] (under `alloc`) for reusable
/// zero-warm-allocation gradient evaluation.
pub struct ReverseTape<'a, F> {
    storage: RefCell<TapeStorage<'a, F>>,
}

impl<'a, F: Float> ReverseTape<'a, F> {
    /// Construct a zero-allocation tape backed by caller-provided node scratch.
    #[inline]
    #[must_use]
    pub fn from_scratch(nodes: &'a mut [TapeNode<F>]) -> Self {
        Self {
            storage: RefCell::new(TapeStorage::Scratch {
                nodes,
                len: 0,
                overflowed: false,
            }),
        }
    }

    /// Number of recorded nodes on the tape.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.storage.borrow().len()
    }

    /// Whether no nodes have been recorded yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current node capacity (fixed for scratch tapes; allocated capacity for owned tapes).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.storage.borrow().capacity()
    }

    /// Whether a fixed scratch tape ran out of space during forward recording.
    #[inline]
    #[must_use]
    pub fn overflowed(&self) -> bool {
        self.storage.borrow().overflowed()
    }

    /// Clear all recorded nodes while preserving allocated capacity for zero-alloc reuse.
    #[inline]
    pub fn reset(&self) {
        self.storage.borrow_mut().truncate(0);
    }

    /// Capture a checkpoint at the current tape length.
    #[inline]
    #[must_use]
    pub fn checkpoint(&self) -> TapeCheckpoint {
        TapeCheckpoint { len: self.len() }
    }

    /// Rewind the tape back to a previously saved [`TapeCheckpoint`], retaining
    /// all earlier variables and allocated capacity.
    #[inline]
    pub fn rewind(&self, cp: TapeCheckpoint) {
        self.storage.borrow_mut().truncate(cp.len);
    }

    /// Record a leaf independent variable on the tape.
    #[inline]
    #[must_use]
    pub fn var(&self, value: F) -> RevVar<'_, 'a, F> {
        let id = self.storage.borrow_mut().push(TapeNode::empty());

        RevVar {
            id,
            value,
            tape: self,
        }
    }

    /// Record a constant value (leaf with zero parents) on the tape.
    #[inline]
    #[must_use]
    pub fn constant(&self, value: F) -> RevVar<'_, 'a, F> {
        self.var(value)
    }

    #[inline]
    fn push_unary(&self, parent: usize, partial: F, value: F) -> RevVar<'_, 'a, F> {
        let id = self.storage.borrow_mut().push(TapeNode {
            parents: [parent, 0],
            partials: [partial, F::ZERO],
            arity: 1,
        });

        RevVar {
            id,
            value,
            tape: self,
        }
    }

    #[inline]
    fn push_binary(&self, p0: usize, d0: F, p1: usize, d1: F, value: F) -> RevVar<'_, 'a, F> {
        let id = self.storage.borrow_mut().push(TapeNode {
            parents: [p0, p1],
            partials: [d0, d1],
            arity: 2,
        });

        RevVar {
            id,
            value,
            tape: self,
        }
    }

    /// Run a reverse adjoint sweep seeded with `adjoints[output.id()] = 1.0`,
    /// writing partial derivatives for every node into `adjoints[..self.len()]`
    /// with **zero heap allocation**.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::CapacityExceeded`] if a scratch tape overflowed,
    /// [`ReverseError::InvalidVariable`] if `output` is out of bounds, or
    /// [`ReverseError::LengthMismatch`] if `adjoints.len() < self.len()`.
    pub fn backward_into(
        &self,
        output: RevVar<'_, 'a, F>,
        adjoints: &mut [F],
    ) -> Result<(), ReverseError> {
        let storage = self.storage.borrow();

        if storage.overflowed() {
            return Err(ReverseError::CapacityExceeded {
                capacity: storage.capacity(),
            });
        }

        let len = storage.len();

        if output.id >= len {
            return Err(ReverseError::InvalidVariable { id: output.id, len });
        }

        if adjoints.len() < len {
            return Err(ReverseError::LengthMismatch {
                expected: len,
                actual: adjoints.len(),
            });
        }

        for slot in &mut adjoints[..len] {
            *slot = F::ZERO;
        }

        adjoints[output.id] = F::ONE;

        let nodes = storage.nodes();

        for i in (0..=output.id).rev() {
            let adj = adjoints[i];

            if adj == F::ZERO {
                continue;
            }

            let node = nodes[i];

            if node.arity >= 1 {
                adjoints[node.parents[0]] += adj * node.partials[0];
            }

            if node.arity == 2 {
                adjoints[node.parents[1]] += adj * node.partials[1];
            }
        }

        Ok(())
    }

    /// Propagate caller-seeded adjoints (e.g. vector-Jacobian products for
    /// multi-output graphs) backward through the entire tape without allocating.
    ///
    /// Caller must initialize `adjoints[..self.len()]` with desired output seeds
    /// (typically zero everywhere except the seeded outputs).
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::CapacityExceeded`] or [`ReverseError::LengthMismatch`].
    pub fn propagate_adjoints(&self, adjoints: &mut [F]) -> Result<(), ReverseError> {
        let storage = self.storage.borrow();

        if storage.overflowed() {
            return Err(ReverseError::CapacityExceeded {
                capacity: storage.capacity(),
            });
        }

        let len = storage.len();

        if adjoints.len() < len {
            return Err(ReverseError::LengthMismatch {
                expected: len,
                actual: adjoints.len(),
            });
        }

        let nodes = storage.nodes();

        for i in (0..len).rev() {
            let adj = adjoints[i];

            if adj == F::ZERO {
                continue;
            }

            let node = nodes[i];

            if node.arity >= 1 {
                adjoints[node.parents[0]] += adj * node.partials[0];
            }

            if node.arity == 2 {
                adjoints[node.parents[1]] += adj * node.partials[1];
            }
        }

        Ok(())
    }

    /// Extract the gradient with respect to `inputs` into `grad`, using caller
    /// `adjoints` scratch (`adjoints.len() >= self.len()`) with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Propagates tape/length errors and rejects mismatched `grad.len() != inputs.len()`.
    pub fn gradient_with_scratch(
        &self,
        inputs: &[RevVar<'_, 'a, F>],
        output: RevVar<'_, 'a, F>,
        adjoints: &mut [F],
        grad: &mut [F],
    ) -> Result<(), ReverseError> {
        if grad.len() != inputs.len() {
            return Err(ReverseError::LengthMismatch {
                expected: inputs.len(),
                actual: grad.len(),
            });
        }

        self.backward_into(output, adjoints)?;

        let len = self.len();

        for (slot, &var) in grad.iter_mut().zip(inputs) {
            if var.id >= len {
                return Err(ReverseError::InvalidVariable { id: var.id, len });
            }

            *slot = adjoints[var.id];
        }

        Ok(())
    }
}

#[cfg(feature = "alloc")]
impl<F: Float> ReverseTape<'static, F> {
    /// Construct an empty heap-backed tape.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            storage: RefCell::new(TapeStorage::Owned(Vec::new())),
        }
    }

    /// Construct a heap-backed tape pre-allocated for `capacity` operations so
    /// warm forward/backward evaluations perform zero heap allocations.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            storage: RefCell::new(TapeStorage::Owned(Vec::with_capacity(capacity))),
        }
    }

    /// Run a reverse sweep from `output` and return the full adjoint vector.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::InvalidVariable`] if `output` is out of bounds.
    pub fn backward(&self, output: RevVar<'_, 'static, F>) -> Result<Vec<F>, ReverseError> {
        let mut adjoints = vec![F::ZERO; self.len()];
        self.backward_into(output, &mut adjoints)?;

        Ok(adjoints)
    }

    /// Compute the gradient with respect to `inputs` into `grad`, reusing
    /// `adjoint_scratch` so repeated calls perform zero heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates tape/variable/length errors.
    pub fn gradient_into(
        &self,
        inputs: &[RevVar<'_, 'static, F>],
        output: RevVar<'_, 'static, F>,
        adjoint_scratch: &mut Vec<F>,
        grad: &mut [F],
    ) -> Result<(), ReverseError> {
        let needed = self.len();

        if adjoint_scratch.len() < needed {
            adjoint_scratch.resize(needed, F::ZERO);
        }

        self.gradient_with_scratch(inputs, output, adjoint_scratch, grad)
    }
}

#[cfg(feature = "alloc")]
impl<F: Float> Default for ReverseTape<'static, F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Active scalar variable recorded on a [`ReverseTape`].
///
/// `Copy`, lightweight (index + primal value + tape reference), and supports
/// standard arithmetic operators and elementary functions.
pub struct RevVar<'t, 'a, F> {
    id: usize,
    value: F,
    tape: &'t ReverseTape<'a, F>,
}

impl<F: Copy> Copy for RevVar<'_, '_, F> {}

impl<F: Copy> Clone for RevVar<'_, '_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: fmt::Debug> fmt::Debug for RevVar<'_, '_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevVar")
            .field("id", &self.id)
            .field("value", &self.value)
            .finish()
    }
}

impl<'t, 'a, F: Float> RevVar<'t, 'a, F> {
    /// Node index on the owning [`ReverseTape`].
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.id
    }

    /// Primal scalar value.
    #[inline]
    #[must_use]
    pub const fn value(self) -> F {
        self.value
    }

    /// Multiplicative inverse `1 / self`.
    #[inline]
    #[must_use]
    pub fn recip(self) -> Self {
        let inv = F::ONE / self.value;
        self.tape.push_unary(self.id, -(inv * inv), inv)
    }

    /// Absolute value `|self|` (subgradient `signum(self)` for nonzero values, `0` at `0`).
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        let d = if self.value > F::ZERO {
            F::ONE
        } else if self.value < F::ZERO {
            -F::ONE
        } else {
            F::ZERO
        };

        self.tape.push_unary(self.id, d, self.value.abs())
    }

    /// Square root `sqrt(self)`.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        let s = self.value.sqrt();
        let d = F::ONE / ((F::ONE + F::ONE) * s);

        self.tape.push_unary(self.id, d, s)
    }

    /// Cube root `cbrt(self)`.
    #[inline]
    #[must_use]
    pub fn cbrt(self) -> Self {
        let c = self.value.cbrt();
        let d = F::ONE / (F::from_f64(3.0) * c * c);

        self.tape.push_unary(self.id, d, c)
    }

    /// Integer power `self^n`.
    #[inline]
    #[must_use]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return self.tape.constant(F::ONE);
        }

        if n == 1 {
            return self;
        }

        let v = self.value.powi(n);
        let d = F::from_f64(f64::from(n)) * self.value.powi(n - 1);

        self.tape.push_unary(self.id, d, v)
    }

    /// Real power `self^p`.
    #[inline]
    #[must_use]
    pub fn powf(self, p: F) -> Self {
        if p == F::ZERO {
            return self.tape.constant(F::ONE);
        }

        let v = self.value.powf(p);
        let d = p * self.value.powf(p - F::ONE);

        self.tape.push_unary(self.id, d, v)
    }

    /// General power `self^exp` where both base and exponent are active variables.
    #[inline]
    #[must_use]
    pub fn pow_var(self, exp: Self) -> Self {
        let v = self.value.powf(exp.value);
        let d_base = exp.value * self.value.powf(exp.value - F::ONE);
        let d_exp = v * self.value.ln();

        self.tape.push_binary(self.id, d_base, exp.id, d_exp, v)
    }

    /// Natural exponential `exp(self)`.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        self.tape.push_unary(self.id, e, e)
    }

    /// Base-2 exponential `2^self`.
    #[inline]
    #[must_use]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        self.tape.push_unary(self.id, e * F::LN_2, e)
    }

    /// `exp(self) - 1`.
    #[inline]
    #[must_use]
    pub fn exp_m1(self) -> Self {
        let v = self.value.exp_m1();
        self.tape.push_unary(self.id, self.value.exp(), v)
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Self {
        self.tape
            .push_unary(self.id, F::ONE / self.value, self.value.ln())
    }

    /// `ln(1 + self)`.
    #[inline]
    #[must_use]
    pub fn ln_1p(self) -> Self {
        self.tape
            .push_unary(self.id, F::ONE / (F::ONE + self.value), self.value.ln_1p())
    }

    /// Base-2 logarithm `log2(self)`.
    #[inline]
    #[must_use]
    pub fn log2(self) -> Self {
        self.tape
            .push_unary(self.id, F::ONE / (self.value * F::LN_2), self.value.log2())
    }

    /// Base-10 logarithm `log10(self)`.
    #[inline]
    #[must_use]
    pub fn log10(self) -> Self {
        self.tape.push_unary(
            self.id,
            F::ONE / (self.value * F::LN_10),
            self.value.log10(),
        )
    }

    /// Sine `sin(self)`.
    #[inline]
    #[must_use]
    pub fn sin(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.tape.push_unary(self.id, c, s)
    }

    /// Cosine `cos(self)`.
    #[inline]
    #[must_use]
    pub fn cos(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.tape.push_unary(self.id, -s, c)
    }

    /// Simultaneous `(sin(self), cos(self))`.
    #[inline]
    #[must_use]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();

        (
            self.tape.push_unary(self.id, c, s),
            self.tape.push_unary(self.id, -s, c),
        )
    }

    /// Tangent `tan(self)`.
    #[inline]
    #[must_use]
    pub fn tan(self) -> Self {
        let t = self.value.tan();
        self.tape.push_unary(self.id, F::ONE + t * t, t)
    }

    /// Inverse sine `asin(self)`.
    #[inline]
    #[must_use]
    pub fn asin(self) -> Self {
        let d = F::ONE / (F::ONE - self.value * self.value).sqrt();
        self.tape.push_unary(self.id, d, self.value.asin())
    }

    /// Inverse cosine `acos(self)`.
    #[inline]
    #[must_use]
    pub fn acos(self) -> Self {
        let d = -F::ONE / (F::ONE - self.value * self.value).sqrt();
        self.tape.push_unary(self.id, d, self.value.acos())
    }

    /// Inverse tangent `atan(self)`.
    #[inline]
    #[must_use]
    pub fn atan(self) -> Self {
        let d = F::ONE / (F::ONE + self.value * self.value);
        self.tape.push_unary(self.id, d, self.value.atan())
    }

    /// Four-quadrant inverse tangent `atan2(self, x)`.
    #[inline]
    #[must_use]
    pub fn atan2(self, x: Self) -> Self {
        let r = self.value.hypot(x.value);
        let y_s = self.value / r;
        let x_s = x.value / r;

        self.tape
            .push_binary(self.id, x_s / r, x.id, -y_s / r, self.value.atan2(x.value))
    }

    /// Hyperbolic sine `sinh(self)`.
    #[inline]
    #[must_use]
    pub fn sinh(self) -> Self {
        self.tape
            .push_unary(self.id, self.value.cosh(), self.value.sinh())
    }

    /// Hyperbolic cosine `cosh(self)`.
    #[inline]
    #[must_use]
    pub fn cosh(self) -> Self {
        self.tape
            .push_unary(self.id, self.value.sinh(), self.value.cosh())
    }

    /// Hyperbolic tangent `tanh(self)`.
    #[inline]
    #[must_use]
    pub fn tanh(self) -> Self {
        let t = self.value.tanh();
        self.tape.push_unary(self.id, F::ONE - t * t, t)
    }

    /// Inverse hyperbolic sine `asinh(self)`.
    #[inline]
    #[must_use]
    pub fn asinh(self) -> Self {
        let d = F::ONE / self.value.hypot(F::ONE);
        self.tape.push_unary(self.id, d, self.value.asinh())
    }

    /// Inverse hyperbolic cosine `acosh(self)`.
    #[inline]
    #[must_use]
    pub fn acosh(self) -> Self {
        let d = F::ONE / ((self.value - F::ONE).sqrt() * (self.value + F::ONE).sqrt());
        self.tape.push_unary(self.id, d, self.value.acosh())
    }

    /// Inverse hyperbolic tangent `atanh(self)`.
    #[inline]
    #[must_use]
    pub fn atanh(self) -> Self {
        let d = F::ONE / (F::ONE - self.value * self.value);
        self.tape.push_unary(self.id, d, self.value.atanh())
    }

    /// Overflow-safe Euclidean hypotenuse `hypot(self, other)`.
    #[inline]
    #[must_use]
    pub fn hypot(self, other: Self) -> Self {
        let h = self.value.hypot(other.value);
        let (dx, dy) = if h == F::ZERO {
            (F::ZERO, F::ZERO)
        } else {
            (self.value / h, other.value / h)
        };

        self.tape.push_binary(self.id, dx, other.id, dy, h)
    }

    /// Error function `erf(self)`.
    #[inline]
    #[must_use]
    pub fn erf(self) -> Self {
        let d = F::from_f64(core::f64::consts::FRAC_2_SQRT_PI) * (-(self.value * self.value)).exp();
        self.tape.push_unary(self.id, d, core_erf(self.value))
    }

    /// Complementary error function `erfc(self)`.
    #[inline]
    #[must_use]
    pub fn erfc(self) -> Self {
        let d =
            -F::from_f64(core::f64::consts::FRAC_2_SQRT_PI) * (-(self.value * self.value)).exp();
        self.tape.push_unary(self.id, d, core_erfc(self.value))
    }
}

impl<'t, 'a, F: Float> Neg for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.tape.push_unary(self.id, -F::ONE, -self.value)
    }
}

impl<'t, 'a, F: Float> Add for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.tape
            .push_binary(self.id, F::ONE, rhs.id, F::ONE, self.value + rhs.value)
    }
}

impl<'t, 'a, F: Float> Sub for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.tape
            .push_binary(self.id, F::ONE, rhs.id, -F::ONE, self.value - rhs.value)
    }
}

impl<'t, 'a, F: Float> Mul for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.tape.push_binary(
            self.id,
            rhs.value,
            rhs.id,
            self.value,
            self.value * rhs.value,
        )
    }
}

impl<'t, 'a, F: Float> Div for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = F::ONE / rhs.value;
        let q = self.value * inv;

        self.tape.push_binary(self.id, inv, rhs.id, -q * inv, q)
    }
}

impl<'t, 'a, F: Float> Add<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        self.tape.push_unary(self.id, F::ONE, self.value + rhs)
    }
}

impl<'t, 'a, F: Float> Sub<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        self.tape.push_unary(self.id, F::ONE, self.value - rhs)
    }
}

impl<'t, 'a, F: Float> Mul<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        self.tape.push_unary(self.id, rhs, self.value * rhs)
    }
}

impl<'t, 'a, F: Float> Div<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;
        self.tape.push_unary(self.id, inv, self.value * inv)
    }
}

macro_rules! impl_left_scalar_rev {
    ($f:ty) => {
        impl<'t, 'a> Add<RevVar<'t, 'a, $f>> for $f {
            type Output = RevVar<'t, 'a, $f>;

            #[inline]
            fn add(self, rhs: RevVar<'t, 'a, $f>) -> Self::Output {
                rhs.tape.push_unary(rhs.id, 1.0, self + rhs.value)
            }
        }

        impl<'t, 'a> Sub<RevVar<'t, 'a, $f>> for $f {
            type Output = RevVar<'t, 'a, $f>;

            #[inline]
            fn sub(self, rhs: RevVar<'t, 'a, $f>) -> Self::Output {
                rhs.tape.push_unary(rhs.id, -1.0, self - rhs.value)
            }
        }

        impl<'t, 'a> Mul<RevVar<'t, 'a, $f>> for $f {
            type Output = RevVar<'t, 'a, $f>;

            #[inline]
            fn mul(self, rhs: RevVar<'t, 'a, $f>) -> Self::Output {
                rhs.tape.push_unary(rhs.id, self, self * rhs.value)
            }
        }

        impl<'t, 'a> Div<RevVar<'t, 'a, $f>> for $f {
            type Output = RevVar<'t, 'a, $f>;

            #[inline]
            fn div(self, rhs: RevVar<'t, 'a, $f>) -> Self::Output {
                let inv = 1.0 / rhs.value;
                let q = self * inv;
                rhs.tape.push_unary(rhs.id, -q * inv, q)
            }
        }
    };
}

impl_left_scalar_rev!(f32);
impl_left_scalar_rev!(f64);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dual;

    #[test]
    fn scratch_tape_computes_exact_gradients_with_zero_heap_allocation() {
        let mut nodes = [TapeNode::<f64>::empty(); 64];
        let mut adjoints = [0.0_f64; 64];
        let tape = ReverseTape::from_scratch(&mut nodes);

        let x = tape.var(1.25);
        let y = tape.var(-0.75);
        let z = (x * y).sin() + x.exp() / (y * y + 1.0) - (x.hypot(y)).ln();

        let mut grad = [0.0_f64; 2];
        tape.gradient_with_scratch(&[x, y], z, &mut adjoints, &mut grad)
            .unwrap();

        // Compare against forward Dual AD.
        let fx = |u: Dual<f64>| {
            let v = Dual::constant(-0.75);
            (u * v).sin() + u.exp() / (v * v + 1.0) - u.hypot(v).ln()
        };
        let fy = |v: Dual<f64>| {
            let u = Dual::constant(1.25);
            (u * v).sin() + u.exp() / (v * v + 1.0) - u.hypot(v).ln()
        };

        assert!((grad[0] - fx(Dual::variable(1.25)).tangent()).abs() < 1e-14);
        assert!((grad[1] - fy(Dual::variable(-0.75)).tangent()).abs() < 1e-14);

        // Overflowing scratch returns CapacityExceeded without panicking.
        let mut tiny = [TapeNode::<f64>::empty(); 2];
        let small_tape = ReverseTape::from_scratch(&mut tiny);
        let a = small_tape.var(1.0);
        let b = small_tape.var(2.0);
        let c = a + b;
        let mut adj = [0.0_f64; 4];

        assert_eq!(
            small_tape.backward_into(c, &mut adj),
            Err(ReverseError::CapacityExceeded { capacity: 2 })
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn owned_tape_1000d_gradient_and_checkpoint_zero_warm_allocations() {
        let n = 1000_usize;
        let tape = ReverseTape::<f64>::with_capacity(16_384);
        let mut adjoint_scratch = Vec::with_capacity(16_384);
        let mut grad = vec![0.0_f64; n];
        let initial_cap = tape.capacity();
        let initial_adj_cap = adjoint_scratch.capacity();

        for iter in 0..3 {
            tape.reset();

            let mut vars = Vec::with_capacity(n);
            let mut xs = Vec::with_capacity(n);

            for i in 0..n {
                let x = 0.001 * (i as f64 + 1.0) + 0.1 * (iter as f64);
                xs.push(x);
                vars.push(tape.var(x));
            }

            let cp = tape.checkpoint();

            // Rosenbrock-like 1000-D nonlinear sum.
            let mut sum = tape.constant(0.0);

            for i in 0..(n - 1) {
                let d = vars[i + 1] - vars[i] * vars[i];
                let o = 1.0 - vars[i];
                sum = sum + d * d * 100.0 + o * o;
            }

            tape.gradient_into(&vars, sum, &mut adjoint_scratch, &mut grad)
                .unwrap();

            // Verify neither tape nor adjoint scratch grew during any pass.
            assert_eq!(tape.capacity(), initial_cap);
            assert_eq!(adjoint_scratch.capacity(), initial_adj_cap);

            // Compare all 1,000 gradient components against closed-form analytical Rosenbrock gradient.
            for i in 0..n {
                let mut exact = 0.0_f64;

                if i + 1 < n {
                    exact += -400.0 * xs[i] * (xs[i + 1] - xs[i] * xs[i]) - 2.0 * (1.0 - xs[i]);
                }

                if i > 0 {
                    exact += 200.0 * (xs[i] - xs[i - 1] * xs[i - 1]);
                }

                assert!(
                    (grad[i] - exact).abs() <= 1e-11 * exact.abs().max(1.0),
                    "iter={iter}, i={i}: got {}, exact={exact}",
                    grad[i]
                );
            }

            // Rewind to checkpoint and evaluate a second objective sharing `vars`.
            tape.rewind(cp);
            assert_eq!(tape.len(), cp.len());

            let linear = vars[0] * 3.0 + vars[n - 1] * (-5.0);
            tape.gradient_into(&vars, linear, &mut adjoint_scratch, &mut grad)
                .unwrap();
            assert_eq!(tape.capacity(), initial_cap);
            assert_eq!(grad[0], 3.0);
            assert_eq!(grad[n - 1], -5.0);
            assert_eq!(grad[500], 0.0);
        }
    }
}
