use broomstick_views::{MatrixView, MatrixViewMut, ShapeError, VectorView};

use super::{
    EnclosureError, EnclosureScalar, Interval,
    hardware::{Batch, Operation},
    kernel as k,
};

/// A failed checked bulk operation. Shape and domain failures leave output intact.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BatchError {
    /// The input and output lengths differ.
    #[error("invalid batch shape ({0})")]
    Shape(#[from] ShapeError),
    /// An input pair failed a domain check.
    #[error("enclosure at index {index} failed ({source})")]
    Element {
        /// Zero-based index of the first invalid pair.
        index: usize,
        /// Reason this pair cannot be evaluated.
        source: EnclosureError,
    },
}

fn lengths(expected: usize, actual: usize) -> Result<(), ShapeError> {
    if expected == actual {
        Ok(())
    } else {
        Err(ShapeError::LengthMismatch { expected, actual })
    }
}

#[inline]
fn binary<F: EnclosureScalar>(
    batch: &Batch,
    a: Interval<F>,
    b: Interval<F>,
    op: Operation,
) -> Interval<F> {
    Interval::raw(
        a.bounds
            .zip(b.bounds)
            .map(|(a, b)| batch.calculate(a, b, op)),
    )
}

fn elementwise<F: EnclosureScalar>(
    left: &[Interval<F>],
    right: &[Interval<F>],
    output: &mut [Interval<F>],
    op: Operation,
) -> Result<(), ShapeError> {
    lengths(left.len(), right.len())?;
    lengths(left.len(), output.len())?;

    if output.is_empty() {
        return Ok(());
    }

    let batch = Batch::new();

    for ((&a, &b), out) in left.iter().zip(right).zip(output) {
        *out = binary(&batch, a, b, op);
    }

    Ok(())
}

macro_rules! elementwise {
    ($name:ident, $op:ident, $doc:literal) => {
        #[doc = $doc]
        /// No allocations. Each call uses one hardware rounding scope where supported.
        ///
        /// # Errors
        ///
        /// A length mismatch leaves the output unchanged.
        pub fn $name<F: EnclosureScalar>(
            left: &[Interval<F>],
            right: &[Interval<F>],
            output: &mut [Interval<F>],
        ) -> Result<(), ShapeError> {
            elementwise(left, right, output, Operation::$op)
        }
    };
}

elementwise!(
    add_into,
    Add,
    "Elementwise enclosing addition into existing storage."
);
elementwise!(
    sub_into,
    Sub,
    "Elementwise enclosing subtraction into existing storage."
);
elementwise!(
    mul_into,
    Mul,
    "Elementwise enclosing multiplication into existing storage."
);

/// Elementwise checked division. Empty operands propagate before the zero-domain
/// check. All lengths and domains are checked before any output is written.
/// The first nonempty pair whose divisor contains zero reports its logical index.
///
/// # Errors
///
/// Reports unequal lengths or the first invalid pair. The destination is unchanged.
pub fn checked_div_into<F: EnclosureScalar>(
    left: &[Interval<F>],
    right: &[Interval<F>],
    output: &mut [Interval<F>],
) -> Result<(), BatchError> {
    lengths(left.len(), right.len())?;
    lengths(left.len(), output.len())?;

    for (index, (&a, &b)) in left.iter().zip(right).enumerate() {
        if !a.is_empty() && b.contains(k::zero()) {
            return Err(BatchError::Element {
                index,
                source: EnclosureError::DivisionByZero,
            });
        }
    }

    elementwise(left, right, output, Operation::Div)?;

    Ok(())
}

/// Enclosing sum in input order. The empty slice sums to zero.
pub fn sum<F: EnclosureScalar>(values: &[Interval<F>]) -> Interval<F> {
    if values.is_empty() {
        return Interval::ZERO;
    }

    let batch = Batch::new();

    values.iter().fold(Interval::ZERO, |sum, &x| {
        binary(&batch, sum, x, Operation::Add)
    })
}

/// Enclosing dot product in input order. Slice lengths must agree.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] for different vector lengths.
pub fn dot<F: EnclosureScalar>(
    a: &[Interval<F>],
    b: &[Interval<F>],
) -> Result<Interval<F>, ShapeError> {
    dot_view(VectorView::from_slice(a), VectorView::from_slice(b))
}

/// Enclosing dot product of strided vectors.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] for different vector lengths.
pub fn dot_view<F: EnclosureScalar>(
    left: VectorView<'_, Interval<F>>,
    right: VectorView<'_, Interval<F>>,
) -> Result<Interval<F>, ShapeError> {
    lengths(left.len(), right.len())?;

    if left.is_empty() {
        return Ok(Interval::ZERO);
    }

    let batch = Batch::new();

    Ok(left
        .iter()
        .zip(right.iter())
        .fold(Interval::ZERO, |sum, (&a, &b)| {
            let product = binary(&batch, a, b, Operation::Mul);
            binary(&batch, sum, product, Operation::Add)
        }))
}

/// Enclosing matrix product. Validate all dimensions before writing output.
///
/// # Errors
///
/// Rejects incompatible dimensions before writing the output.
pub fn gemm<F: EnclosureScalar>(
    left: MatrixView<'_, Interval<F>>,
    right: MatrixView<'_, Interval<F>>,
    mut output: MatrixViewMut<'_, Interval<F>>,
) -> Result<(), ShapeError> {
    lengths(left.ncols(), right.nrows())?;

    let expected = (left.nrows(), right.ncols());

    if output.shape() != expected {
        return Err(ShapeError::ShapeMismatch {
            expected,
            actual: output.shape(),
        });
    }

    if output.is_empty() {
        return Ok(());
    }

    let batch = Batch::new();

    for r in 0..left.nrows() {
        for c in 0..right.ncols() {
            let mut sum = Interval::ZERO;

            for k in 0..left.ncols() {
                let product = binary(&batch, left[(r, k)], right[(k, c)], Operation::Mul);
                sum = binary(&batch, sum, product, Operation::Add);
            }

            output[(r, c)] = sum;
        }
    }

    Ok(())
}
