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
use core::cell::Cell;
#[cfg(feature = "alloc")]
use core::cell::RefCell;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::special::{erf as core_erf, erfc as core_erfc};
use broomstick_core::{Elementary, Float, Magnitude, One, Zero};

use crate::{Dual, DualBatch, HyperDual, Jet};

/// Sentinel parent index denoting an unused parent slot in [`TapeNode`].
const NO_PARENT: u32 = u32::MAX;

/// Maximum number of nodes addressable by `u32` parent indices (`u32::MAX` is reserved as sentinel).
const MAX_TAPE_NODES: usize = u32::MAX as usize;

/// Small/medium/large stack-buffer tiers for zero-heap-allocation `hvp_into`.
const HVP_STACK_SMALL: usize = 64;
const HVP_STACK_MEDIUM: usize = 256;
const HVP_STACK_LARGE: usize = 1024;

/// Scalar element supporting special functions (`erf`, `erfc`) on a [`ReverseTape`].
///
/// Core [`ReverseTape`] and [`RevVar`] operations work for any [`Elementary`]
/// scalar (including primitive floats `f32`/`f64`, [`Dual<F>`], [`DualBatch<F, W>`],
/// [`Jet<F, N>`], and [`HyperDual<F>`]), preserving full compatibility with
/// generic `F: Float` callers while enabling forward-over-reverse composition
/// via `ReverseTape<Dual<F>>`.
pub trait TapeScalar: Elementary {
    /// Evaluate the error function `erf(self)`.
    fn tape_erf(self) -> Self;

    /// Evaluate the complementary error function `erfc(self)`.
    fn tape_erfc(self) -> Self;
}

impl TapeScalar for f32 {
    #[inline]
    fn tape_erf(self) -> Self {
        core_erf(self)
    }

    #[inline]
    fn tape_erfc(self) -> Self {
        core_erfc(self)
    }
}

impl TapeScalar for f64 {
    #[inline]
    fn tape_erf(self) -> Self {
        core_erf(self)
    }

    #[inline]
    fn tape_erfc(self) -> Self {
        core_erfc(self)
    }
}

impl<F: Float> TapeScalar for Dual<F> {
    #[inline]
    fn tape_erf(self) -> Self {
        self.erf()
    }

    #[inline]
    fn tape_erfc(self) -> Self {
        self.erfc()
    }
}

impl<F: Float, const W: usize> TapeScalar for DualBatch<F, W> {
    #[inline]
    fn tape_erf(self) -> Self {
        self.erf()
    }

    #[inline]
    fn tape_erfc(self) -> Self {
        self.erfc()
    }
}

impl<F: Float, const N: usize> TapeScalar for Jet<F, N> {
    #[inline]
    fn tape_erf(self) -> Self {
        self.erf()
    }

    #[inline]
    fn tape_erfc(self) -> Self {
        self.erfc()
    }
}

impl<F: Float> TapeScalar for HyperDual<F> {
    #[inline]
    fn tape_erf(self) -> Self {
        self.erf()
    }

    #[inline]
    fn tape_erfc(self) -> Self {
        self.erfc()
    }
}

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
/// Compact 24-byte layout for `f64` (16 bytes for `f32`): two local partial
/// derivatives and two `u32` parent indices using `u32::MAX` as the absent-parent
/// sentinel. Construct caller-owned stack scratch via `[TapeNode::empty(); N]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapeNode<F> {
    partials: [F; 2],
    parents: [u32; 2],
}

impl<F: Zero> TapeNode<F> {
    /// Empty placeholder node for initializing caller-owned scratch slices.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            partials: [F::ZERO, F::ZERO],
            parents: [NO_PARENT, NO_PARENT],
        }
    }
}

impl<F: Zero> Default for TapeNode<F> {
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
        nodes: &'a [Cell<TapeNode<F>>],
        len: Cell<usize>,
        overflowed: Cell<bool>,
    },
    #[cfg(feature = "alloc")]
    Owned {
        nodes: RefCell<Vec<TapeNode<F>>>,
        overflowed: Cell<bool>,
    },
}

impl<F: Elementary> TapeStorage<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Scratch { len, .. } => len.get(),
            #[cfg(feature = "alloc")]
            Self::Owned { nodes, .. } => nodes.borrow().len(),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        match self {
            Self::Scratch { nodes, .. } => nodes.len().min(MAX_TAPE_NODES),
            #[cfg(feature = "alloc")]
            Self::Owned { nodes, .. } => nodes.borrow().capacity().min(MAX_TAPE_NODES),
        }
    }

    #[inline]
    fn overflowed(&self) -> bool {
        match self {
            Self::Scratch { overflowed, .. } => overflowed.get(),
            #[cfg(feature = "alloc")]
            Self::Owned { overflowed, .. } => overflowed.get(),
        }
    }

    #[inline]
    fn push(&self, node: TapeNode<F>) -> u32 {
        match self {
            Self::Scratch {
                nodes,
                len,
                overflowed,
            } => {
                let id = len.get();

                if id < nodes.len() && id < MAX_TAPE_NODES {
                    nodes[id].set(node);
                    len.set(id + 1);
                    id as u32
                } else {
                    overflowed.set(true);
                    0
                }
            }
            #[cfg(feature = "alloc")]
            Self::Owned { nodes, overflowed } => {
                let mut v = nodes.borrow_mut();
                let id = v.len();

                if id < MAX_TAPE_NODES {
                    v.push(node);
                    id as u32
                } else {
                    overflowed.set(true);
                    0
                }
            }
        }
    }

    #[inline]
    fn push_pair(&self, first: TapeNode<F>, second: TapeNode<F>) -> (u32, u32) {
        match self {
            Self::Scratch {
                nodes,
                len,
                overflowed,
            } => {
                let id0 = len.get();
                let id1 = id0.saturating_add(1);

                if id1 < nodes.len() && id1 < MAX_TAPE_NODES {
                    nodes[id0].set(first);
                    nodes[id1].set(second);
                    len.set(id1 + 1);
                    (id0 as u32, id1 as u32)
                } else {
                    overflowed.set(true);
                    (0, 0)
                }
            }
            #[cfg(feature = "alloc")]
            Self::Owned { nodes, overflowed } => {
                let mut v = nodes.borrow_mut();
                let id0 = v.len();
                let id1 = id0.saturating_add(1);

                if id1 < MAX_TAPE_NODES {
                    v.push(first);
                    v.push(second);
                    (id0 as u32, id1 as u32)
                } else {
                    overflowed.set(true);
                    (0, 0)
                }
            }
        }
    }

    #[inline]
    fn truncate(&self, new_len: usize) {
        match self {
            Self::Scratch {
                len, overflowed, ..
            } => {
                if new_len <= len.get() {
                    len.set(new_len);
                    overflowed.set(false);
                }
            }
            #[cfg(feature = "alloc")]
            Self::Owned { nodes, overflowed } => {
                let mut v = nodes.borrow_mut();

                if new_len <= v.len() {
                    v.truncate(new_len);
                    overflowed.set(false);
                }
            }
        }
    }
    #[inline]
    fn sweep_range(&self, end_inclusive: usize, adjoints: &mut [F]) {
        match self {
            Self::Scratch { nodes, .. } => {
                let active_nodes = &nodes[..=end_inclusive];
                let active_adj = &mut adjoints[..=end_inclusive];

                for i in (0..=end_inclusive).rev() {
                    let adj = active_adj[i];

                    if adj == F::ZERO {
                        continue;
                    }

                    propagate_node(active_nodes[i].get(), adj, active_adj);
                }
            }
            #[cfg(feature = "alloc")]
            Self::Owned { nodes, .. } => {
                let borrowed = nodes.borrow();
                let active_nodes = &borrowed[..=end_inclusive];
                let active_adj = &mut adjoints[..=end_inclusive];

                for i in (0..=end_inclusive).rev() {
                    let adj = active_adj[i];

                    if adj == F::ZERO {
                        continue;
                    }

                    propagate_node(active_nodes[i], adj, active_adj);
                }
            }
        }
    }
}

#[inline(always)]
fn propagate_node<F: Elementary>(node: TapeNode<F>, adj: F, adjoints: &mut [F]) {
    let p0 = node.parents[0];

    if p0 != NO_PARENT {
        adjoints[p0 as usize] += adj * node.partials[0];

        let p1 = node.parents[1];

        if p1 != NO_PARENT {
            adjoints[p1 as usize] += adj * node.partials[1];
        }
    }
}

/// Wengert tape recording scalar computational graphs for reverse-mode AD.
///
/// Use [`ReverseTape::from_scratch`] for pure `#![no_std]` zero-allocation
/// operation, or [`ReverseTape::with_capacity`] (under `alloc`) for reusable
/// zero-warm-allocation gradient evaluation. Parameterizing over [`Dual<F>`]
/// (`ReverseTape<Dual<F>>`) enables single-pass forward-over-reverse
/// Hessian-vector products via [`hvp_into`].
pub struct ReverseTape<'a, F> {
    storage: TapeStorage<'a, F>,
}

impl<'a, F: Elementary> ReverseTape<'a, F> {
    /// Construct a zero-allocation tape backed by caller-provided node scratch.
    #[inline]
    #[must_use]
    pub fn from_scratch(nodes: &'a mut [TapeNode<F>]) -> Self {
        Self {
            storage: TapeStorage::Scratch {
                nodes: Cell::from_mut(nodes).as_slice_of_cells(),
                len: Cell::new(0),
                overflowed: Cell::new(false),
            },
        }
    }

    /// Number of recorded nodes on the tape.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.storage.len()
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
        self.storage.capacity()
    }

    /// Whether a tape ran out of node capacity during forward recording.
    #[inline]
    #[must_use]
    pub fn overflowed(&self) -> bool {
        self.storage.overflowed()
    }

    /// Clear all recorded nodes while preserving allocated capacity for zero-alloc reuse.
    #[inline]
    pub fn reset(&self) {
        self.storage.truncate(0);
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
        self.storage.truncate(cp.len);
    }

    /// Record a leaf independent variable on the tape.
    #[inline]
    #[must_use]
    pub fn var(&self, value: F) -> RevVar<'_, 'a, F> {
        let id = self.storage.push(TapeNode::empty());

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
    fn push_unary(&self, parent: u32, partial: F, value: F) -> RevVar<'_, 'a, F> {
        let id = self.storage.push(TapeNode {
            partials: [partial, F::ZERO],
            parents: [parent, NO_PARENT],
        });

        RevVar {
            id,
            value,
            tape: self,
        }
    }

    #[inline]
    fn push_unary_pair(
        &self,
        parent: u32,
        partial_a: F,
        value_a: F,
        partial_b: F,
        value_b: F,
    ) -> (RevVar<'_, 'a, F>, RevVar<'_, 'a, F>) {
        let (id_a, id_b) = self.storage.push_pair(
            TapeNode {
                partials: [partial_a, F::ZERO],
                parents: [parent, NO_PARENT],
            },
            TapeNode {
                partials: [partial_b, F::ZERO],
                parents: [parent, NO_PARENT],
            },
        );

        (
            RevVar {
                id: id_a,
                value: value_a,
                tape: self,
            },
            RevVar {
                id: id_b,
                value: value_b,
                tape: self,
            },
        )
    }

    #[inline]
    fn push_binary(&self, p0: u32, d0: F, p1: u32, d1: F, value: F) -> RevVar<'_, 'a, F> {
        let id = self.storage.push(TapeNode {
            partials: [d0, d1],
            parents: [p0, p1],
        });

        RevVar {
            id,
            value,
            tape: self,
        }
    }

    /// Run a reverse adjoint sweep seeded with `adjoints[output.id()] = 1.0`,
    /// zeroing and populating `adjoints[..=output.id()]` with **zero heap
    /// allocation**.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::CapacityExceeded`] if the tape overflowed,
    /// [`ReverseError::InvalidVariable`] if `output` is out of bounds, or
    /// [`ReverseError::LengthMismatch`] if `adjoints.len() <= output.id()`.
    pub fn backward_into(
        &self,
        output: RevVar<'_, 'a, F>,
        adjoints: &mut [F],
    ) -> Result<(), ReverseError> {
        if self.storage.overflowed() {
            return Err(ReverseError::CapacityExceeded {
                capacity: self.storage.capacity(),
            });
        }

        let len = self.storage.len();
        let out_id = output.id as usize;

        if out_id >= len {
            return Err(ReverseError::InvalidVariable { id: out_id, len });
        }

        if adjoints.len() <= out_id {
            return Err(ReverseError::LengthMismatch {
                expected: out_id + 1,
                actual: adjoints.len(),
            });
        }

        let active_adj = &mut adjoints[..=out_id];
        active_adj.fill(F::ZERO);
        active_adj[out_id] = F::ONE;

        self.storage.sweep_range(out_id, adjoints);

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
        if self.storage.overflowed() {
            return Err(ReverseError::CapacityExceeded {
                capacity: self.storage.capacity(),
            });
        }

        let len = self.storage.len();

        if adjoints.len() < len {
            return Err(ReverseError::LengthMismatch {
                expected: len,
                actual: adjoints.len(),
            });
        }

        if len > 0 {
            self.storage.sweep_range(len - 1, adjoints);
        }

        Ok(())
    }

    /// Extract the gradient with respect to `inputs` into `grad`, using caller
    /// `adjoints` scratch (`adjoints.len() > output.id()`) with zero heap allocation.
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
        let out_id = output.id as usize;

        for (slot, &var) in grad.iter_mut().zip(inputs) {
            let vid = var.id as usize;

            if vid >= len {
                return Err(ReverseError::InvalidVariable { id: vid, len });
            }

            *slot = if vid <= out_id {
                adjoints[vid]
            } else {
                F::ZERO
            };
        }

        Ok(())
    }
}

#[cfg(feature = "alloc")]
impl<F: Elementary> ReverseTape<'static, F> {
    /// Construct an empty heap-backed tape.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            storage: TapeStorage::Owned {
                nodes: RefCell::new(Vec::new()),
                overflowed: Cell::new(false),
            },
        }
    }

    /// Construct a heap-backed tape pre-allocated for `capacity` operations so
    /// warm forward/backward evaluations perform zero heap allocations.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            storage: TapeStorage::Owned {
                nodes: RefCell::new(Vec::with_capacity(capacity)),
                overflowed: Cell::new(false),
            },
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
        let needed = (output.id as usize) + 1;

        if adjoint_scratch.len() < needed {
            adjoint_scratch.resize(needed, F::ZERO);
        }

        self.gradient_with_scratch(inputs, output, adjoint_scratch, grad)
    }
}

#[cfg(feature = "alloc")]
impl<F: Elementary> Default for ReverseTape<'static, F> {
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
    id: u32,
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

impl<'t, 'a, F: Elementary> RevVar<'t, 'a, F> {
    /// Node index on the owning [`ReverseTape`].
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.id as usize
    }

    /// Primal scalar value.
    #[inline]
    #[must_use]
    pub const fn value(self) -> F {
        self.value
    }

    /// Construct a constant node on the same [`ReverseTape`].
    #[inline]
    pub(crate) fn tape_constant(self, value: F) -> Self {
        self.tape.constant(value)
    }

    /// Push a unary elementary node referencing `self` onto the owning tape.
    #[inline]
    pub(crate) fn push_unary_op(self, partial: F, value: F) -> Self {
        self.tape.push_unary(self.id, partial, value)
    }

    /// Push a paired unary elementary operation referencing `self` onto the owning tape.
    #[inline]
    pub(crate) fn push_unary_pair_op(
        self,
        partial_a: F,
        value_a: F,
        partial_b: F,
        value_b: F,
    ) -> (Self, Self) {
        self.tape
            .push_unary_pair(self.id, partial_a, value_a, partial_b, value_b)
    }

    /// Push a binary elementary operation referencing `(self, rhs)` onto the owning tape.
    #[inline]
    pub(crate) fn push_binary_op(self, rhs: Self, d_self: F, d_rhs: F, value: F) -> Self {
        self.tape.push_binary(self.id, d_self, rhs.id, d_rhs, value)
    }

    /// Multiplicative inverse `1 / self`.
    #[inline]
    #[must_use]
    pub fn recip(self) -> Self {
        let inv = F::ONE / self.value;
        self.tape.push_unary(self.id, -(inv * inv), inv)
    }

    /// Fused multiply-add `self * a + b`.
    #[inline]
    #[must_use]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    /// Absolute value `|self|` (subgradient `signum(self)` for nonzero values, `0` at `0`).
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        let r = self.value.real();

        if r > F::Real::ZERO {
            self.tape.push_unary(self.id, F::ONE, self.value)
        } else if r < F::Real::ZERO {
            self.tape.push_unary(self.id, -F::ONE, -self.value)
        } else if r == F::Real::ZERO {
            self.tape.push_unary(self.id, F::ZERO, F::ZERO)
        } else {
            self.tape.push_unary(
                self.id,
                F::from_real(F::Real::NAN),
                F::from_real(F::Real::NAN),
            )
        }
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
        let d = F::ONE / (c * c).scale(F::Real::from_f64(3.0));

        self.tape.push_unary(self.id, d, c)
    }

    /// Integer power `self^n`.
    #[inline]
    #[must_use]
    pub fn powi(self, n: i32) -> Self {
        match n {
            0 => self.tape.constant(F::ONE),
            1 => self,
            2 => {
                let v = self.value * self.value;
                let d = (F::ONE + F::ONE) * self.value;

                self.tape.push_unary(self.id, d, v)
            }
            -1 => self.recip(),
            n if n > 0 => {
                let p_nm1 = self.value.powi(n - 1);
                let v = p_nm1 * self.value;
                let d = p_nm1.scale(F::Real::from_f64(f64::from(n)));

                self.tape.push_unary(self.id, d, v)
            }
            _ => {
                let v = self.value.powi(n);
                let d = (v / self.value).scale(F::Real::from_f64(f64::from(n)));

                self.tape.push_unary(self.id, d, v)
            }
        }
    }

    /// Real power `self^p`.
    #[inline]
    #[must_use]
    pub fn powf(self, p: F::Real) -> Self {
        if p == F::Real::ZERO {
            return self.tape.constant(F::ONE);
        }

        if p == F::Real::ONE {
            return self;
        }

        let v = self.value.powf(p);
        let d = if self.value.real() != F::Real::ZERO {
            (v / self.value).scale(p)
        } else {
            self.value.powf(p - F::Real::ONE).scale(p)
        };

        self.tape.push_unary(self.id, d, v)
    }

    /// General power `self^exp` where both base and exponent are active variables.
    #[inline]
    #[must_use]
    pub fn pow_var(self, exp: Self) -> Self {
        let exp_real = exp.value.real();
        let exp_is_real = exp.value == F::from_real(exp_real);
        let v = if exp_is_real {
            self.value.powf(exp_real)
        } else {
            (exp.value * self.value.ln()).exp()
        };

        let d_base = if self.value.real() != F::Real::ZERO {
            exp.value * (v / self.value)
        } else if exp_is_real {
            exp.value * self.value.powf(exp_real - F::Real::ONE)
        } else {
            exp.value * ((exp.value - F::ONE) * self.value.ln()).exp()
        };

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
        self.tape.push_unary(self.id, e.scale(F::Real::LN_2), e)
    }

    /// `exp(self) - 1`.
    #[inline]
    #[must_use]
    pub fn exp_m1(self) -> Self {
        let v = self.value.exp_m1();
        self.tape.push_unary(self.id, v + F::ONE, v)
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
        self.tape.push_unary(
            self.id,
            F::ONE / self.value.scale(F::Real::LN_2),
            self.value.log2(),
        )
    }

    /// Base-10 logarithm `log10(self)`.
    #[inline]
    #[must_use]
    pub fn log10(self) -> Self {
        self.tape.push_unary(
            self.id,
            F::ONE / self.value.scale(F::Real::LN_10),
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

        self.tape.push_unary_pair(self.id, c, s, -s, c)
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
        let y_r = self.value.real();
        let x_r = x.value.real();

        if x_r == F::Real::ZERO && y_r == F::Real::ZERO {
            return self.tape.push_binary(
                self.id,
                F::ZERO,
                x.id,
                F::ZERO,
                F::from_real(y_r.atan2(x_r)),
            );
        }

        let m = x_r.abs().max(y_r.abs());
        let inv_m = F::Real::ONE / m;
        let y_s = self.value.scale(inv_m);
        let x_s = x.value.scale(inv_m);
        let r_sq_s = x_s * x_s + y_s * y_s;
        let d_y = (x_s / r_sq_s).scale(inv_m);
        let d_x = (-y_s / r_sq_s).scale(inv_m);

        let val = if x_r.abs() >= y_r.abs() {
            let base = (self.value / x.value).atan();

            if x_r > F::Real::ZERO {
                base
            } else if y_r.is_sign_negative() {
                base - F::from_real(F::Real::PI)
            } else {
                base + F::from_real(F::Real::PI)
            }
        } else {
            let base = (x.value / self.value).atan();

            if y_r > F::Real::ZERO {
                F::from_real(F::Real::FRAC_PI_2) - base
            } else {
                -F::from_real(F::Real::FRAC_PI_2) - base
            }
        };

        self.tape.push_binary(self.id, d_y, x.id, d_x, val)
    }

    /// Hyperbolic sine `sinh(self)`.
    #[inline]
    #[must_use]
    pub fn sinh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        self.tape.push_unary(self.id, c, s)
    }

    /// Hyperbolic cosine `cosh(self)`.
    #[inline]
    #[must_use]
    pub fn cosh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        self.tape.push_unary(self.id, s, c)
    }

    /// Simultaneous `(sinh(self), cosh(self))`.
    #[inline]
    #[must_use]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.value.sinh_cosh();
        self.tape.push_unary_pair(self.id, c, s, s, c)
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
        let m = self.value.real().abs().max(F::Real::ONE);
        let inv_m = F::Real::ONE / m;
        let xs = self.value.scale(inv_m);
        let os = F::from_real(inv_m);
        let denom = (xs * xs + os * os).sqrt().scale(m);

        self.tape
            .push_unary(self.id, F::ONE / denom, self.value.asinh())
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
        let m = self.value.real().abs().max(other.value.real().abs());

        if m == F::Real::ZERO {
            return self
                .tape
                .push_binary(self.id, F::ZERO, other.id, F::ZERO, F::ZERO);
        }

        let inv_m = F::Real::ONE / m;
        let xs = self.value.scale(inv_m);
        let ys = other.value.scale(inv_m);
        let hs = (xs * xs + ys * ys).sqrt();
        let h = hs.scale(m);

        self.tape
            .push_binary(self.id, xs / hs, other.id, ys / hs, h)
    }
}

impl<'t, 'a, F: TapeScalar> RevVar<'t, 'a, F> {
    /// Error function `erf(self)`.
    #[inline]
    #[must_use]
    pub fn erf(self) -> Self {
        let d = (-(self.value * self.value))
            .exp()
            .scale(F::Real::FRAC_2_SQRT_PI);

        self.tape.push_unary(self.id, d, self.value.tape_erf())
    }

    /// Complementary error function `erfc(self)`.
    #[inline]
    #[must_use]
    pub fn erfc(self) -> Self {
        let d = (-(self.value * self.value))
            .exp()
            .scale(-F::Real::FRAC_2_SQRT_PI);

        self.tape.push_unary(self.id, d, self.value.tape_erfc())
    }
}

impl<'t, 'a, F: Elementary> Neg for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.tape.push_unary(self.id, -F::ONE, -self.value)
    }
}

impl<'t, 'a, F: Elementary> Add for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.tape
            .push_binary(self.id, F::ONE, rhs.id, F::ONE, self.value + rhs.value)
    }
}

impl<'t, 'a, F: Elementary> Sub for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.tape
            .push_binary(self.id, F::ONE, rhs.id, -F::ONE, self.value - rhs.value)
    }
}

impl<'t, 'a, F: Elementary> Mul for RevVar<'t, 'a, F> {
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

impl<'t, 'a, F: Elementary> Div for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = F::ONE / rhs.value;
        let q = self.value * inv;

        self.tape.push_binary(self.id, inv, rhs.id, -q * inv, q)
    }
}

impl<'t, 'a, F: Elementary> AddAssign for RevVar<'t, 'a, F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<'t, 'a, F: Elementary> SubAssign for RevVar<'t, 'a, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<'t, 'a, F: Elementary> MulAssign for RevVar<'t, 'a, F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<'t, 'a, F: Elementary> DivAssign for RevVar<'t, 'a, F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<'t, 'a, F: Elementary> Add<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        Self {
            id: self.id,
            value: self.value + rhs,
            tape: self.tape,
        }
    }
}

impl<'t, 'a, F: Elementary> Sub<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        Self {
            id: self.id,
            value: self.value - rhs,
            tape: self.tape,
        }
    }
}

impl<'t, 'a, F: Elementary> Mul<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        self.tape.push_unary(self.id, rhs, self.value * rhs)
    }
}

impl<'t, 'a, F: Elementary> Div<F> for RevVar<'t, 'a, F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;
        self.tape.push_unary(self.id, inv, self.value * inv)
    }
}

impl<'t, 'a, F: Float> Add<F> for RevVar<'t, 'a, Dual<F>> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        Self {
            id: self.id,
            value: self.value + rhs,
            tape: self.tape,
        }
    }
}

impl<'t, 'a, F: Float> Sub<F> for RevVar<'t, 'a, Dual<F>> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        Self {
            id: self.id,
            value: self.value - rhs,
            tape: self.tape,
        }
    }
}

impl<'t, 'a, F: Float> Mul<F> for RevVar<'t, 'a, Dual<F>> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, Dual::constant(rhs), self.value * rhs)
    }
}

impl<'t, 'a, F: Float> Div<F> for RevVar<'t, 'a, Dual<F>> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;
        self.tape
            .push_unary(self.id, Dual::constant(inv), self.value * inv)
    }
}

macro_rules! impl_left_scalar_rev {
    ($f:ty) => {
        impl<'t, 'a> Add<RevVar<'t, 'a, $f>> for $f {
            type Output = RevVar<'t, 'a, $f>;

            #[inline]
            fn add(self, rhs: RevVar<'t, 'a, $f>) -> Self::Output {
                RevVar {
                    id: rhs.id,
                    value: self + rhs.value,
                    tape: rhs.tape,
                }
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

        impl<'t, 'a> Add<RevVar<'t, 'a, Dual<$f>>> for $f {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn add(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                RevVar {
                    id: rhs.id,
                    value: self + rhs.value,
                    tape: rhs.tape,
                }
            }
        }

        impl<'t, 'a> Sub<RevVar<'t, 'a, Dual<$f>>> for $f {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn sub(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                rhs.tape
                    .push_unary(rhs.id, Dual::constant(-1.0), self - rhs.value)
            }
        }

        impl<'t, 'a> Mul<RevVar<'t, 'a, Dual<$f>>> for $f {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn mul(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                rhs.tape
                    .push_unary(rhs.id, Dual::constant(self), self * rhs.value)
            }
        }

        impl<'t, 'a> Div<RevVar<'t, 'a, Dual<$f>>> for $f {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn div(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                let inv = Dual::<$f>::ONE / rhs.value;
                let q = inv * self;
                rhs.tape.push_unary(rhs.id, -q * inv, q)
            }
        }

        impl<'t, 'a> Add<RevVar<'t, 'a, Dual<$f>>> for Dual<$f> {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn add(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                RevVar {
                    id: rhs.id,
                    value: self + rhs.value,
                    tape: rhs.tape,
                }
            }
        }

        impl<'t, 'a> Sub<RevVar<'t, 'a, Dual<$f>>> for Dual<$f> {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn sub(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                rhs.tape
                    .push_unary(rhs.id, -Dual::<$f>::ONE, self - rhs.value)
            }
        }

        impl<'t, 'a> Mul<RevVar<'t, 'a, Dual<$f>>> for Dual<$f> {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn mul(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                rhs.tape.push_unary(rhs.id, self, self * rhs.value)
            }
        }

        impl<'t, 'a> Div<RevVar<'t, 'a, Dual<$f>>> for Dual<$f> {
            type Output = RevVar<'t, 'a, Dual<$f>>;

            #[inline]
            fn div(self, rhs: RevVar<'t, 'a, Dual<$f>>) -> Self::Output {
                let inv = Dual::<$f>::ONE / rhs.value;
                let q = self * inv;
                rhs.tape.push_unary(rhs.id, -q * inv, q)
            }
        }
    };
}

impl_left_scalar_rev!(f32);
impl_left_scalar_rev!(f64);

/// Execute a forward-over-reverse pass using a fixed-size stack `RevVar` array
/// of capacity `K`, avoiding any heap allocation for `x.len() <= K`.
#[inline(never)]
fn run_hvp_stack<'a, F: Float, const K: usize>(
    tape: &ReverseTape<'a, Dual<F>>,
    x: &[F],
    v: &[F],
    mut f: impl for<'t> FnMut(
        &'t ReverseTape<'a, Dual<F>>,
        &[RevVar<'t, 'a, Dual<F>>],
    ) -> RevVar<'t, 'a, Dual<F>>,
) -> (usize, Dual<F>) {
    let placeholder = RevVar {
        id: NO_PARENT,
        value: Dual::ZERO,
        tape,
    };
    let mut vars = [placeholder; K];
    let n = x.len();

    for i in 0..n {
        vars[i] = tape.var(Dual::new(x[i], v[i]));
    }

    let out = f(tape, &vars[..n]);

    (out.id(), out.value())
}

fn dispatch_hvp_forward<'a, F: Float>(
    tape: &ReverseTape<'a, Dual<F>>,
    x: &[F],
    v: &[F],
    mut f: impl for<'t> FnMut(
        &'t ReverseTape<'a, Dual<F>>,
        &[RevVar<'t, 'a, Dual<F>>],
    ) -> RevVar<'t, 'a, Dual<F>>,
) -> Result<(usize, Dual<F>), ReverseError> {
    let n = x.len();

    if n == 0 {
        let out = f(tape, &[]);
        return Ok((out.id(), out.value()));
    }

    if n <= HVP_STACK_SMALL {
        return Ok(run_hvp_stack::<F, HVP_STACK_SMALL>(tape, x, v, f));
    }

    if n <= HVP_STACK_MEDIUM {
        return Ok(run_hvp_stack::<F, HVP_STACK_MEDIUM>(tape, x, v, f));
    }

    if n <= HVP_STACK_LARGE {
        return Ok(run_hvp_stack::<F, HVP_STACK_LARGE>(tape, x, v, f));
    }

    #[cfg(feature = "alloc")]
    {
        let mut vars = Vec::with_capacity(n);

        for (&xi, &vi) in x.iter().zip(v) {
            vars.push(tape.var(Dual::new(xi, vi)));
        }

        let out = f(tape, &vars);
        Ok((out.id(), out.value()))
    }

    #[cfg(not(feature = "alloc"))]
    {
        Err(ReverseError::CapacityExceeded {
            capacity: HVP_STACK_LARGE,
        })
    }
}

/// Pure `#![no_std]` single-pass forward-over-reverse Hessian-vector product
/// `hvp_out = ∇²f(x) v` and gradient `grad_out = ∇f(x)` using caller-owned
/// scratch buffers (`nodes`, `adjoints`) with zero heap allocation.
///
/// Returns `(f(x), ∇f(x) · v)`.
///
/// # Errors
///
/// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
/// propagates [`ReverseError::CapacityExceeded`] / [`ReverseError::InvalidVariable`]
/// from the underlying scratch tape.
pub fn hvp_and_grad_with_scratch<F: Float>(
    nodes: &mut [TapeNode<Dual<F>>],
    adjoints: &mut [Dual<F>],
    x: &[F],
    v: &[F],
    f: impl for<'t, 'a> FnMut(
        &'t ReverseTape<'a, Dual<F>>,
        &[RevVar<'t, 'a, Dual<F>>],
    ) -> RevVar<'t, 'a, Dual<F>>,
    grad_out: &mut [F],
    hvp_out: &mut [F],
) -> Result<(F, F), ReverseError> {
    let n = x.len();

    if v.len() != n {
        return Err(ReverseError::LengthMismatch {
            expected: n,
            actual: v.len(),
        });
    }

    if grad_out.len() != n {
        return Err(ReverseError::LengthMismatch {
            expected: n,
            actual: grad_out.len(),
        });
    }

    if hvp_out.len() != n {
        return Err(ReverseError::LengthMismatch {
            expected: n,
            actual: hvp_out.len(),
        });
    }

    let tape = ReverseTape::from_scratch(nodes);
    let (out_id, out_val) = dispatch_hvp_forward(&tape, x, v, f)?;

    if n == 0 {
        return Ok(out_val.into_parts());
    }

    let out_var = RevVar {
        id: out_id as u32,
        value: out_val,
        tape: &tape,
    };

    tape.backward_into(out_var, adjoints)?;

    for i in 0..n {
        if i <= out_id {
            grad_out[i] = adjoints[i].value;
            hvp_out[i] = adjoints[i].tangent;
        } else {
            grad_out[i] = F::ZERO;
            hvp_out[i] = F::ZERO;
        }
    }

    Ok(out_val.into_parts())
}

/// Pure `#![no_std]` single-pass forward-over-reverse Hessian-vector product
/// `hvp_out = ∇²f(x) v` using caller-owned scratch buffers (`nodes`, `adjoints`)
/// with zero heap allocation.
///
/// Returns the primal value `f(x)`.
///
/// # Errors
///
/// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
/// propagates tape errors.
pub fn hvp_with_scratch<F: Float>(
    nodes: &mut [TapeNode<Dual<F>>],
    adjoints: &mut [Dual<F>],
    x: &[F],
    v: &[F],
    f: impl for<'t, 'a> FnMut(
        &'t ReverseTape<'a, Dual<F>>,
        &[RevVar<'t, 'a, Dual<F>>],
    ) -> RevVar<'t, 'a, Dual<F>>,
    hvp_out: &mut [F],
) -> Result<F, ReverseError> {
    let n = x.len();

    if v.len() != n {
        return Err(ReverseError::LengthMismatch {
            expected: n,
            actual: v.len(),
        });
    }

    if hvp_out.len() != n {
        return Err(ReverseError::LengthMismatch {
            expected: n,
            actual: hvp_out.len(),
        });
    }

    let tape = ReverseTape::from_scratch(nodes);
    let (out_id, out_val) = dispatch_hvp_forward(&tape, x, v, f)?;

    if n == 0 {
        return Ok(out_val.value);
    }

    let out_var = RevVar {
        id: out_id as u32,
        value: out_val,
        tape: &tape,
    };

    tape.backward_into(out_var, adjoints)?;

    for (i, slot) in hvp_out.iter_mut().enumerate() {
        *slot = if i <= out_id {
            adjoints[i].tangent
        } else {
            F::ZERO
        };
    }

    Ok(out_val.value)
}

/// Reusable zero-warm-allocation workspace for exact forward-over-reverse
/// Hessian-vector products `∇²f(x) v` via `ReverseTape<Dual<F>>`.
///
/// Compatible with Newton–CG (`minimancer`), trust-region Krylov methods, and
/// Riemannian Hamiltonian Monte Carlo.
#[cfg(feature = "alloc")]
pub struct HvpWorkspace<F: 'static> {
    tape: ReverseTape<'static, Dual<F>>,
    adjoints: Vec<Dual<F>>,
}

#[cfg(feature = "alloc")]
impl<F: Float> HvpWorkspace<F> {
    /// Create an empty workspace that grows on its first evaluation.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            tape: ReverseTape::new(),
            adjoints: Vec::new(),
        }
    }

    /// Create a workspace pre-allocated for `tape_capacity` tape nodes so even
    /// the first evaluation performs zero heap allocations.
    #[inline]
    #[must_use]
    pub fn with_capacity(tape_capacity: usize) -> Self {
        Self {
            tape: ReverseTape::with_capacity(tape_capacity),
            adjoints: Vec::with_capacity(tape_capacity),
        }
    }

    /// Current allocated capacity of the internal forward-over-reverse tape.
    #[inline]
    #[must_use]
    pub fn tape_capacity(&self) -> usize {
        self.tape.capacity()
    }

    /// Current allocated capacity of the internal adjoint scratch vector.
    #[inline]
    #[must_use]
    pub fn adjoint_capacity(&self) -> usize {
        self.adjoints.capacity()
    }

    /// Create a borrowed [`HvpSession`] with pre-allocated input variable storage
    /// for zero warm allocations at arbitrary problem dimension `n` (including
    /// `n > 1024`).
    #[inline]
    #[must_use]
    pub fn session(&mut self, dim_capacity: usize) -> HvpSession<'_, F> {
        HvpSession {
            tape: &self.tape,
            adjoints: &mut self.adjoints,
            vars: Vec::with_capacity(dim_capacity),
        }
    }

    /// Compute both `grad_out = ∇f(x)` and `hvp_out = ∇²f(x) v` in a single
    /// forward-over-reverse pass, returning `(f(x), ∇f(x) · v)`.
    ///
    /// Warm calls perform zero heap allocations for `x.len() <= 1024` (use
    /// [`Self::session`] for zero warm allocations at larger dimensions).
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
    /// propagates tape errors.
    pub fn hvp_and_grad_into(
        &mut self,
        x: &[F],
        v: &[F],
        f: impl for<'t> FnMut(
            &'t ReverseTape<'static, Dual<F>>,
            &[RevVar<'t, 'static, Dual<F>>],
        ) -> RevVar<'t, 'static, Dual<F>>,
        grad_out: &mut [F],
        hvp_out: &mut [F],
    ) -> Result<(F, F), ReverseError> {
        let n = x.len();

        if v.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: v.len(),
            });
        }

        if grad_out.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: grad_out.len(),
            });
        }

        if hvp_out.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: hvp_out.len(),
            });
        }

        self.tape.reset();

        let (out_id, out_val) = dispatch_hvp_forward(&self.tape, x, v, f)?;

        if n == 0 {
            return Ok(out_val.into_parts());
        }

        let needed = out_id + 1;

        if self.adjoints.len() < needed {
            self.adjoints.resize(needed, Dual::ZERO);
        }

        let out_var = RevVar {
            id: out_id as u32,
            value: out_val,
            tape: &self.tape,
        };

        self.tape.backward_into(out_var, &mut self.adjoints)?;

        for i in 0..n {
            if i <= out_id {
                grad_out[i] = self.adjoints[i].value;
                hvp_out[i] = self.adjoints[i].tangent;
            } else {
                grad_out[i] = F::ZERO;
                hvp_out[i] = F::ZERO;
            }
        }

        Ok(out_val.into_parts())
    }

    /// Compute the exact Hessian-vector product `hvp_out = ∇²f(x) v` in a single
    /// forward-over-reverse pass, returning `f(x)`.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
    /// propagates tape errors.
    pub fn hvp_into(
        &mut self,
        x: &[F],
        v: &[F],
        f: impl for<'t> FnMut(
            &'t ReverseTape<'static, Dual<F>>,
            &[RevVar<'t, 'static, Dual<F>>],
        ) -> RevVar<'t, 'static, Dual<F>>,
        hvp_out: &mut [F],
    ) -> Result<F, ReverseError> {
        let n = x.len();

        if v.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: v.len(),
            });
        }

        if hvp_out.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: hvp_out.len(),
            });
        }

        self.tape.reset();

        let (out_id, out_val) = dispatch_hvp_forward(&self.tape, x, v, f)?;

        if n == 0 {
            return Ok(out_val.value);
        }

        let needed = out_id + 1;

        if self.adjoints.len() < needed {
            self.adjoints.resize(needed, Dual::ZERO);
        }

        let out_var = RevVar {
            id: out_id as u32,
            value: out_val,
            tape: &self.tape,
        };

        self.tape.backward_into(out_var, &mut self.adjoints)?;

        for (i, slot) in hvp_out.iter_mut().enumerate() {
            *slot = if i <= out_id {
                self.adjoints[i].tangent
            } else {
                F::ZERO
            };
        }

        Ok(out_val.value)
    }
}

#[cfg(feature = "alloc")]
impl<F: Float> Default for HvpWorkspace<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed HVP execution session with pre-allocated input variable storage,
/// guaranteeing zero warm heap allocations for arbitrarily large dimension `n`.
#[cfg(feature = "alloc")]
pub struct HvpSession<'t, F: 'static> {
    tape: &'t ReverseTape<'static, Dual<F>>,
    adjoints: &'t mut Vec<Dual<F>>,
    vars: Vec<RevVar<'t, 'static, Dual<F>>>,
}

#[cfg(feature = "alloc")]
impl<'t, F: Float> HvpSession<'t, F> {
    /// Compute both `grad_out = ∇f(x)` and `hvp_out = ∇²f(x) v`, returning
    /// `(f(x), ∇f(x) · v)` with zero warm heap allocations at any dimension.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
    /// propagates tape errors.
    pub fn hvp_and_grad_into(
        &mut self,
        x: &[F],
        v: &[F],
        mut f: impl FnMut(
            &'t ReverseTape<'static, Dual<F>>,
            &[RevVar<'t, 'static, Dual<F>>],
        ) -> RevVar<'t, 'static, Dual<F>>,
        grad_out: &mut [F],
        hvp_out: &mut [F],
    ) -> Result<(F, F), ReverseError> {
        let n = x.len();

        if v.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: v.len(),
            });
        }

        if grad_out.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: grad_out.len(),
            });
        }

        if hvp_out.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: hvp_out.len(),
            });
        }

        self.tape.reset();
        self.vars.clear();

        for (&xi, &vi) in x.iter().zip(v) {
            self.vars.push(self.tape.var(Dual::new(xi, vi)));
        }

        let out = f(self.tape, &self.vars);

        if n == 0 {
            return Ok(out.value().into_parts());
        }

        let out_id = out.id();
        let needed = out_id + 1;

        if self.adjoints.len() < needed {
            self.adjoints.resize(needed, Dual::ZERO);
        }

        self.tape.backward_into(out, self.adjoints)?;

        for i in 0..n {
            if i <= out_id {
                grad_out[i] = self.adjoints[i].value;
                hvp_out[i] = self.adjoints[i].tangent;
            } else {
                grad_out[i] = F::ZERO;
                hvp_out[i] = F::ZERO;
            }
        }

        Ok(out.value().into_parts())
    }

    /// Compute `hvp_out = ∇²f(x) v`, returning `f(x)` with zero warm heap
    /// allocations at any dimension.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
    /// propagates tape errors.
    pub fn hvp_into(
        &mut self,
        x: &[F],
        v: &[F],
        mut f: impl FnMut(
            &'t ReverseTape<'static, Dual<F>>,
            &[RevVar<'t, 'static, Dual<F>>],
        ) -> RevVar<'t, 'static, Dual<F>>,
        hvp_out: &mut [F],
    ) -> Result<F, ReverseError> {
        let n = x.len();

        if v.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: v.len(),
            });
        }

        if hvp_out.len() != n {
            return Err(ReverseError::LengthMismatch {
                expected: n,
                actual: hvp_out.len(),
            });
        }

        self.tape.reset();
        self.vars.clear();

        for (&xi, &vi) in x.iter().zip(v) {
            self.vars.push(self.tape.var(Dual::new(xi, vi)));
        }

        let out = f(self.tape, &self.vars);

        if n == 0 {
            return Ok(out.value().value);
        }

        let out_id = out.id();
        let needed = out_id + 1;

        if self.adjoints.len() < needed {
            self.adjoints.resize(needed, Dual::ZERO);
        }

        self.tape.backward_into(out, self.adjoints)?;

        for (i, slot) in hvp_out.iter_mut().enumerate() {
            *slot = if i <= out_id {
                self.adjoints[i].tangent
            } else {
                F::ZERO
            };
        }

        Ok(out.value().value)
    }
}

/// Compute the exact Hessian-vector product `hvp_out = ∇²f(x) v` in a single
/// forward-over-reverse pass using a reusable [`HvpWorkspace`].
///
/// Returns `f(x)`. Warm calls perform zero heap allocations for `x.len() <= 1024`.
///
/// # Errors
///
/// Returns [`ReverseError::LengthMismatch`] if `x.len() != v.len()` or
/// `hvp_out.len() != x.len()`, or propagates tape errors.
#[cfg(feature = "alloc")]
pub fn hvp_into<F: Float>(
    workspace: &mut HvpWorkspace<F>,
    x: &[F],
    v: &[F],
    f: impl for<'t> FnMut(
        &'t ReverseTape<'static, Dual<F>>,
        &[RevVar<'t, 'static, Dual<F>>],
    ) -> RevVar<'t, 'static, Dual<F>>,
    hvp_out: &mut [F],
) -> Result<F, ReverseError> {
    workspace.hvp_into(x, v, f, hvp_out)
}

/// Compute both the exact gradient `grad_out = ∇f(x)` and Hessian-vector
/// product `hvp_out = ∇²f(x) v` in a single forward-over-reverse pass using a
/// reusable [`HvpWorkspace`].
///
/// Returns `(f(x), ∇f(x) · v)`.
///
/// # Errors
///
/// Returns [`ReverseError::LengthMismatch`] if slice dimensions disagree, or
/// propagates tape errors.
#[cfg(feature = "alloc")]
pub fn hvp_and_grad_into<F: Float>(
    workspace: &mut HvpWorkspace<F>,
    x: &[F],
    v: &[F],
    f: impl for<'t> FnMut(
        &'t ReverseTape<'static, Dual<F>>,
        &[RevVar<'t, 'static, Dual<F>>],
    ) -> RevVar<'t, 'static, Dual<F>>,
    grad_out: &mut [F],
    hvp_out: &mut [F],
) -> Result<(F, F), ReverseError> {
    workspace.hvp_and_grad_into(x, v, f, grad_out, hvp_out)
}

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

    #[test]
    fn tape_node_size_is_24_bytes_and_scalar_shifts_push_zero_nodes() {
        assert_eq!(core::mem::size_of::<TapeNode<f64>>(), 24);
        assert_eq!(core::mem::size_of::<TapeNode<f32>>(), 16);

        let mut nodes = [TapeNode::<f64>::empty(); 16];
        let mut adjoints = [99.0_f64; 16];
        let tape = ReverseTape::from_scratch(&mut nodes);

        let x = tape.var(2.5);
        let y = tape.var(-1.25);
        let len_after_inputs = tape.len();
        assert_eq!(len_after_inputs, 2);

        // Zero-node scalar shifts keep tape.len() unchanged while preserving primal & derivative.
        let s1 = x + 3.0;
        let s2 = s1 - 1.5;
        let s3 = 4.0 + s2;
        assert_eq!(tape.len(), len_after_inputs);
        assert_eq!(s3.id(), x.id());
        assert!((s3.value() - 8.0).abs() < 1e-15);

        // Verify stale adjoints above output.id() do not leak into gradients!
        let mut grad = [0.0_f64; 2];
        tape.gradient_with_scratch(&[x, y], s3, &mut adjoints, &mut grad)
            .unwrap();
        assert_eq!(grad[0], 1.0);
        assert_eq!(grad[1], 0.0);

        // Left subtraction flips sign and MUST push a node.
        let neg_shift = 10.0 - s3;
        assert_eq!(tape.len(), len_after_inputs + 1);
        assert!((neg_shift.value() - 2.0).abs() < 1e-15);

        // Shifted value participates accurately in downstream nonlinear ops.
        let out = s3 * y + neg_shift * s3;
        tape.gradient_with_scratch(&[x, y], out, &mut adjoints, &mut grad)
            .unwrap();

        // Compare against exact analytical values for s(x) = x + 5.5, out = s*y + (10 - s)*s:
        // d(out)/dx = y + 10 - 2*s, d(out)/dy = s.
        let s_val = 2.5 + 5.5;
        let exact_out = s_val * (-1.25) + (10.0 - s_val) * s_val;
        let exact_dx = -1.25 + 10.0 - 2.0 * s_val;
        let exact_dy = s_val;

        assert!((out.value() - exact_out).abs() < 1e-14);
        assert!((grad[0] - exact_dx).abs() < 1e-14);
        assert!((grad[1] - exact_dy).abs() < 1e-14);
    }

    #[test]
    fn powi_powf_pow_var_and_exp_m1_exact_parity_and_edge_cases() {
        let mut nodes = [TapeNode::<f64>::empty(); 32];
        let mut adjoints = [0.0_f64; 32];

        // 1. powi across negative, zero, positive exponents and x = 0 / x < 0.
        for &n in &[-5_i32, -3, -2, -1, 0, 1, 2, 3, 5] {
            for &xv in &[2.25_f64, -1.5, 0.5] {
                let tape = ReverseTape::from_scratch(&mut nodes);
                let x = tape.var(xv);
                let y = x.powi(n);
                let mut g = [0.0_f64; 1];
                tape.gradient_with_scratch(&[x], y, &mut adjoints, &mut g)
                    .unwrap();

                let exact_v = xv.powi(n);
                let exact_g = if n == 0 {
                    0.0
                } else {
                    f64::from(n) * xv.powi(n - 1)
                };

                assert!(
                    (y.value() - exact_v).abs() <= 1e-13 * exact_v.abs().max(1.0),
                    "powi({xv}, {n}) value mismatch: {} vs {exact_v}",
                    y.value()
                );
                assert!(
                    (g[0] - exact_g).abs() <= 1e-13 * exact_g.abs().max(1.0),
                    "powi({xv}, {n}) grad mismatch: {} vs {exact_g}",
                    g[0]
                );
            }
        }

        // powi at x == 0 for non-negative exponents.
        for &(n, expected_v, expected_g) in
            &[(0, 1.0, 0.0), (1, 0.0, 1.0), (2, 0.0, 0.0), (4, 0.0, 0.0)]
        {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x = tape.var(0.0);
            let y = x.powi(n);
            let mut g = [0.0_f64; 1];
            tape.gradient_with_scratch(&[x], y, &mut adjoints, &mut g)
                .unwrap();

            assert_eq!(y.value(), expected_v);
            assert_eq!(g[0], expected_g);
        }

        // powi at x == +0.0 with negative exponent matches signed infinity behavior.
        {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x = tape.var(0.0);
            let y = x.powi(-2);
            let mut g = [0.0_f64; 1];
            tape.gradient_with_scratch(&[x], y, &mut adjoints, &mut g)
                .unwrap();

            assert!(y.value().is_infinite() && y.value().is_sign_positive());
            assert!(g[0].is_infinite() && g[0].is_sign_negative());
        }

        // 2. powf across positive/negative fractional exponents and x == 0.
        for &p in &[-2.5_f64, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 3.2] {
            for &xv in &[0.35_f64, 2.7] {
                let tape = ReverseTape::from_scratch(&mut nodes);
                let x = tape.var(xv);
                let y = x.powf(p);
                let mut g = [0.0_f64; 1];
                tape.gradient_with_scratch(&[x], y, &mut adjoints, &mut g)
                    .unwrap();

                let exact_v = xv.powf(p);
                let exact_g = if p == 0.0 { 0.0 } else { p * xv.powf(p - 1.0) };

                assert!((y.value() - exact_v).abs() <= 1e-13 * exact_v.abs().max(1.0));
                assert!((g[0] - exact_g).abs() <= 1e-13 * exact_g.abs().max(1.0));
            }
        }

        // powf at x == 0 edge cases.
        for &(p, expected_v, expected_g) in &[(0.0, 1.0, 0.0), (1.0, 0.0, 1.0), (2.5, 0.0, 0.0)] {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x = tape.var(0.0);
            let y = x.powf(p);
            let mut g = [0.0_f64; 1];
            tape.gradient_with_scratch(&[x], y, &mut adjoints, &mut g)
                .unwrap();

            assert_eq!(y.value(), expected_v);
            assert_eq!(g[0], expected_g);
        }

        // pow_var parity vs Dual.
        {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x = tape.var(1.8);
            let e = tape.var(2.3);
            let y = x.pow_var(e);
            let mut g = [0.0_f64; 2];
            tape.gradient_with_scratch(&[x, e], y, &mut adjoints, &mut g)
                .unwrap();

            let exact_v = 1.8_f64.powf(2.3);
            let exact_gx = 2.3 * 1.8_f64.powf(1.3);
            let exact_ge = exact_v * 1.8_f64.ln();

            assert!((y.value() - exact_v).abs() < 1e-14);
            assert!((g[0] - exact_gx).abs() < 1e-13);
            assert!((g[1] - exact_ge).abs() < 1e-13);
        }

        // 3. exp_m1 parity across tiny, negative, and positive arguments.
        for &xv in &[-5.0_f64, -1.0, -1e-10, 0.0, 1e-10, 0.75, 4.2] {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x = tape.var(xv);
            let y = x.exp_m1();
            let mut g = [0.0_f64; 1];
            tape.gradient_with_scratch(&[x], y, &mut adjoints, &mut g)
                .unwrap();

            let exact_v = xv.exp_m1();
            let exact_g = xv.exp();

            assert!((y.value() - exact_v).abs() <= 1e-14 * exact_v.abs().max(1.0));
            assert!((g[0] - exact_g).abs() <= 1e-14 * exact_g.abs().max(1.0));
        }

        // 4. sin_cos single-borrow pair parity.
        {
            let tape = ReverseTape::from_scratch(&mut nodes);
            let x = tape.var(0.9);
            let (s, c) = x.sin_cos();
            let out = s * 2.0 + c * 3.0;
            let mut g = [0.0_f64; 1];
            tape.gradient_with_scratch(&[x], out, &mut adjoints, &mut g)
                .unwrap();

            let exact_g = 2.0 * 0.9_f64.cos() - 3.0 * 0.9_f64.sin();
            assert!((g[0] - exact_g).abs() < 1e-14);
        }
    }
}
