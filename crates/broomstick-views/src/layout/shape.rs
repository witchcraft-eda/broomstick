use super::ShapeError;

/// Compute the logical element count.
///
/// # Errors
///
/// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` exceeds `usize`.
#[inline]
pub fn checked_count(rows: usize, cols: usize) -> Result<usize, ShapeError> {
    rows.checked_mul(cols)
        .ok_or(ShapeError::DimensionOverflow { rows, cols })
}

/// Require two `(rows, columns)` shapes to match exactly.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] with both shapes if either extent differs.
#[inline]
pub fn check_shape(expected: (usize, usize), actual: (usize, usize)) -> Result<(), ShapeError> {
    if expected == actual {
        Ok(())
    } else {
        Err(ShapeError::ShapeMismatch { expected, actual })
    }
}

/// A matrix shape whose element count fits in `usize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub(super) rows: usize,
    pub(super) cols: usize,
}

impl Shape {
    /// Check the product once, including zero extents.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` exceeds `usize`.
    pub fn new(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        checked_count(rows, cols)?;
        Ok(Self { rows, cols })
    }

    /// Number of rows.
    pub const fn rows(self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub const fn cols(self) -> usize {
        self.cols
    }

    /// Logical element count.
    pub const fn len(self) -> usize {
        self.rows * self.cols
    }

    /// Whether either axis is empty.
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Swap the two extents.
    pub const fn transpose(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
        }
    }
}

/// Signed distances between neighboring elements along each axis, in elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strides {
    /// Distance between rows.
    pub row: isize,
    /// Distance between columns.
    pub col: isize,
}
