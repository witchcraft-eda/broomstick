//! Strided 2D layout validation with signed `(rs, cs)` strides.

use core::ops::Range;

mod error;
mod shape;
mod tensor;
mod validation;

pub use error::{LayoutError, ShapeError};
pub use shape::{Shape, Strides, check_shape, checked_count};
pub use tensor::{AoSoALayout, TensorLayout};

/// Logical shape and physical element strides. Storage bounds and exclusive
/// access are checked when the layout is bound to an actual slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    shape: Shape,
    strides: Strides,
}

impl Layout {
    /// Empty row-major layout.
    pub const EMPTY: Self = Self {
        shape: Shape { rows: 0, cols: 0 },
        strides: Strides { row: 0, col: 1 },
    };

    /// Check that the signed displacement between any two elements fits in
    /// `isize`, including after reversing either axis.
    ///
    /// # Errors
    ///
    /// Rejects a displacement outside the signed offset range.
    pub fn new(shape: Shape, strides: Strides) -> Result<Self, LayoutError> {
        let layout = Self { shape, strides };
        layout.offset_bounds()?;
        Ok(layout)
    }

    /// Check dimensions and signed element strides.
    ///
    /// # Errors
    ///
    /// Rejects overflowing element counts or unrepresentable strides.
    pub fn strided(rows: usize, cols: usize, row: isize, col: isize) -> Result<Self, ShapeError> {
        Ok(Self::new(Shape::new(rows, cols)?, Strides { row, col })?)
    }

    /// Logical dimensions.
    pub const fn shape(self) -> Shape {
        self.shape
    }

    /// Signed element strides.
    pub const fn strides(self) -> Strides {
        self.strides
    }

    /// Number of rows.
    pub const fn rows(self) -> usize {
        self.shape.rows
    }

    /// Number of columns.
    pub const fn cols(self) -> usize {
        self.shape.cols
    }

    /// Signed row stride.
    pub const fn row_stride(self) -> isize {
        self.strides.row
    }

    /// Signed column stride.
    pub const fn col_stride(self) -> isize {
        self.strides.col
    }

    /// Construct a tightly packed row-major layout.
    ///
    /// # Errors
    ///
    /// Rejects an unrepresentable stride or span.
    pub fn row_major(shape: Shape) -> Result<Self, LayoutError> {
        let row = if shape.rows <= 1 || shape.cols == 0 {
            isize::try_from(shape.cols).unwrap_or(0)
        } else {
            isize::try_from(shape.cols).map_err(|_| LayoutError::StrideOverflow)?
        };

        Self::new(shape, Strides { row, col: 1 })
    }

    /// Construct a tightly packed column-major layout.
    ///
    /// # Errors
    ///
    /// Rejects an unrepresentable stride or span.
    pub fn col_major(shape: Shape) -> Result<Self, LayoutError> {
        Ok(Self::row_major(shape.transpose())?.transpose())
    }

    /// Check both dimensions and row-major strides.
    ///
    /// # Errors
    ///
    /// Rejects overflowing element counts or unrepresentable strides.
    pub fn try_row_major(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Ok(Self::row_major(Shape::new(rows, cols)?)?)
    }

    /// Check both dimensions and column-major strides.
    ///
    /// # Errors
    ///
    /// Rejects overflowing element counts or unrepresentable strides.
    pub fn try_col_major(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Ok(Self::col_major(Shape::new(rows, cols)?)?)
    }

    /// Contiguous row-major layout checked against a backing slice length.
    ///
    /// # Errors
    ///
    /// Rejects overflowing dimensions, an unrepresentable layout or a short buffer.
    pub fn for_contiguous(rows: usize, cols: usize, len: usize) -> Result<Self, ShapeError> {
        let shape = Shape::new(rows, cols)?;

        if shape.len() > len {
            return Err(LayoutError::ViewOutOfBounds {
                required: shape.len(),
                actual: len,
            }
            .into());
        }

        Ok(Self::row_major(shape)?)
    }

    /// Whether either dimension is zero.
    pub const fn is_empty(self) -> bool {
        self.shape.is_empty()
    }

    /// Number of logical elements.
    pub const fn len(self) -> usize {
        self.shape.len()
    }

    /// Swap axes and strides in constant time.
    pub const fn transpose(self) -> Self {
        Self {
            shape: self.shape.transpose(),
            strides: Strides {
                row: self.strides.col,
                col: self.strides.row,
            },
        }
    }

    /// Returns `true` iff both row and column strides are non-negative.
    ///
    /// Fast SIMD/SME paths require this before converting strides to `usize`.
    #[inline]
    pub const fn is_non_negative_strides(self) -> bool {
        self.row_stride() >= 0 && self.col_stride() >= 0
    }

    #[inline]
    fn checked_offset(self, r: usize, c: usize) -> Result<isize, LayoutError> {
        let r = isize::try_from(r).map_err(|_| LayoutError::StrideOverflow)?;
        let c = isize::try_from(c).map_err(|_| LayoutError::StrideOverflow)?;
        let ro = r
            .checked_mul(self.row_stride())
            .ok_or(LayoutError::StrideOverflow)?;
        let co = c
            .checked_mul(self.col_stride())
            .ok_or(LayoutError::StrideOverflow)?;

        ro.checked_add(co).ok_or(LayoutError::StrideOverflow)
    }

    /// Signed offset from logical origin `(0, 0)` to `(r, c)`.
    ///
    /// # Errors
    /// Reports the first out-of-bounds index or a stride overflow.
    #[inline]
    pub fn index(self, r: usize, c: usize) -> Result<isize, ShapeError> {
        self.check_index(0, r)?;
        self.check_index(1, c)?;

        Ok(self.checked_offset(r, c)?)
    }

    /// Check a row (`axis = 0`) or column (`axis = 1`) index.
    ///
    /// # Errors
    ///
    /// Reports an invalid axis or an index beyond the corresponding extent.
    #[inline]
    pub fn check_index(self, axis: usize, index: usize) -> Result<(), ShapeError> {
        let len = match axis {
            0 => self.rows(),
            1 => self.cols(),
            _ => {
                return Err(ShapeError::IndexOutOfBounds {
                    axis,
                    index,
                    len: 0,
                });
            }
        };

        if index < len {
            Ok(())
        } else {
            Err(ShapeError::IndexOutOfBounds { axis, index, len })
        }
    }

    /// The main diagonal, represented as a single column.
    #[inline]
    pub fn diagonal(self) -> Self {
        let rows = self.rows().min(self.cols());

        // When (1, 1) exists its offset already passed the signed bounds check.
        let row = if rows <= 1 {
            0
        } else {
            self.row_stride() + self.col_stride()
        };

        Self {
            shape: Shape { rows, cols: 1 },
            strides: Strides { row, col: 0 },
        }
    }

    /// Reverse row order. The returned offset locates the new logical origin.
    #[inline]
    pub fn reverse_rows(self) -> (isize, Self) {
        let row = self.row_stride();
        let shift = if self.is_empty() || self.rows() <= 1 {
            0
        } else {
            // Construction checked the signed extent of every active axis.
            (self.rows() - 1) as isize * row
        };

        let strides = Strides {
            row: row.checked_neg().unwrap_or(0),
            ..self.strides
        };

        (shift, Self { strides, ..self })
    }

    /// Reverse column order and return the new origin offset.
    #[inline]
    pub fn reverse_cols(self) -> (isize, Self) {
        let (shift, layout) = self.transpose().reverse_rows();
        (shift, layout.transpose())
    }

    /// Split before row or column `at` and return each part's origin offset and layout.
    ///
    /// # Errors
    ///
    /// Rejects an invalid axis or a split beyond the end of that axis.
    #[inline]
    pub fn split(self, axis: usize, at: usize) -> Result<[(isize, Self); 2], ShapeError> {
        let len = match axis {
            0 => self.rows(),
            1 => self.cols(),
            _ => {
                return Err(ShapeError::InvalidSlice {
                    axis,
                    start: at,
                    end: at,
                    len: 0,
                });
            }
        };

        if at > len {
            return Err(ShapeError::InvalidSlice {
                axis,
                start: at,
                end: at,
                len,
            });
        }

        if axis == 0 {
            Ok([
                self.slice(0..at, 0..self.cols(), (1, 1))?,
                self.slice(at..len, 0..self.cols(), (1, 1))?,
            ])
        } else {
            Ok([
                self.slice(0..self.rows(), 0..at, (1, 1))?,
                self.slice(0..self.rows(), at..len, (1, 1))?,
            ])
        }
    }

    /// Select half-open row and column ranges with positive steps and return the origin offset and layout.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges, zero steps and overflowing offsets or strides.
    #[inline]
    pub fn slice(
        self,
        rows: Range<usize>,
        cols: Range<usize>,
        steps: (usize, usize),
    ) -> Result<(isize, Self), ShapeError> {
        for (axis, range, len) in [(0, &rows, self.rows()), (1, &cols, self.cols())] {
            if range.start > range.end || range.end > len {
                return Err(ShapeError::InvalidSlice {
                    axis,
                    start: range.start,
                    end: range.end,
                    len,
                });
            }
        }

        if steps.0 == 0 || steps.1 == 0 {
            return Err(ShapeError::InvalidStep);
        }

        let nr = (rows.end - rows.start).div_ceil(steps.0);
        let nc = (cols.end - cols.start).div_ceil(steps.1);

        if nr == 0 || nc == 0 {
            return Ok((
                0,
                Self {
                    shape: Shape { rows: nr, cols: nc },
                    ..self
                },
            ));
        }

        let offset = self.checked_offset(rows.start, cols.start)?;
        let rs = if nr <= 1 {
            self.row_stride()
        } else {
            let step = isize::try_from(steps.0).map_err(|_| LayoutError::StrideOverflow)?;

            self.row_stride()
                .checked_mul(step)
                .ok_or(LayoutError::StrideOverflow)?
        };

        let cs = if nc <= 1 {
            self.col_stride()
        } else {
            let step = isize::try_from(steps.1).map_err(|_| LayoutError::StrideOverflow)?;

            self.col_stride()
                .checked_mul(step)
                .ok_or(LayoutError::StrideOverflow)?
        };

        Ok((
            offset,
            Self {
                shape: Shape { rows: nr, cols: nc },
                strides: Strides { row: rs, col: cs },
            },
        ))
    }

    /// True iff logical row-major elements form a single forward contiguous slice from origin.
    #[inline]
    pub fn contiguous(self) -> bool {
        self.rows() == 0
            || self.cols() == 0
            || ((self.cols() <= 1 || self.col_stride() == 1)
                && (self.rows() <= 1
                    || isize::try_from(self.cols()).ok() == Some(self.row_stride())))
    }

    /// Return the leading dimension if this is a forward row-major layout with optional padding.
    #[inline]
    pub fn row_major_ld(self) -> Option<usize> {
        let minor_ok = match self.cols() {
            0 => self.col_stride() >= 0,
            1 => true,
            _ => self.col_stride() == 1,
        };

        if !minor_ok {
            return None;
        }

        let min_ld = self.cols().max(1);

        if self.row_stride() >= 0 && (self.row_stride() as usize) >= min_ld {
            Some(self.row_stride() as usize)
        } else if self.rows() == 1
            || (self.row_stride() >= 0 && (self.rows() == 0 || self.cols() == 0))
        {
            Some(min_ld)
        } else {
            None
        }
    }

    /// Return the leading dimension if this is a forward column-major layout with optional padding.
    #[inline]
    pub fn col_major_ld(self) -> Option<usize> {
        let minor_ok = match self.rows() {
            0 => self.row_stride() >= 0,
            1 => true,
            _ => self.row_stride() == 1,
        };

        if !minor_ok {
            return None;
        }

        let min_ld = self.rows().max(1);

        if self.col_stride() >= 0 && (self.col_stride() as usize) >= min_ld {
            Some(self.col_stride() as usize)
        } else if self.cols() == 1
            || (self.col_stride() >= 0 && (self.cols() == 0 || self.rows() == 0))
        {
            Some(min_ld)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_rows_preserve_general_validation_results() {
        for rows in 0..9 {
            for cols in 0..9 {
                let general = Layout::strided(rows, cols, cols as isize, 1).unwrap();

                for len in 0..82 {
                    let contiguous = Layout::for_contiguous(rows, cols, len).map(|_| ());

                    assert_eq!(
                        contiguous,
                        general.validate(len, false).map_err(ShapeError::from)
                    );
                    assert_eq!(
                        contiguous,
                        general.validate(len, true).map_err(ShapeError::from)
                    );
                }
            }
        }
    }

    #[test]
    fn negative_stride_bounds_and_injectivity() {
        // 2x3 reversed rows and cols starting at index 5 in a 6-element slice:
        let layout = Layout::strided(2, 3, -3, -1).unwrap();

        assert!(!layout.is_non_negative_strides());
        assert_eq!(layout.offset_bounds(), Ok((-5, 0)));
        assert!(layout.validate_with_origin(5, 6, true).is_ok());
        assert!(layout.validate_with_origin(4, 6, true).is_err());
        assert!(layout.validate_with_origin(6, 6, true).is_err());

        // Mixed signs: rs = 3, cs = -1 for 2x3 -> offsets {-2,-1,0,1,2,3} (injective)
        let mixed = Layout::strided(2, 3, 3, -1).unwrap();

        assert_eq!(mixed.offset_bounds(), Ok((-2, 3)));
        assert!(mixed.validate_with_origin(2, 6, true).is_ok());

        // Colliding opposite signs: rs = 2, cs = -1 for 2x3 -> (0,0)=0 collides with (1,2)=0
        let colliding = Layout::strided(2, 3, 2, -1).unwrap();

        assert_eq!(
            colliding.validate_with_origin(2, 6, true),
            Err(LayoutError::OverlappingElements)
        );

        // Shared view allows aliasing:
        assert!(colliding.validate_with_origin(2, 6, false).is_ok());
    }

    #[test]
    fn exhaustive_signed_injectivity_matches_brute_force() {
        for rows in 0..5usize {
            for cols in 0..5usize {
                for rs in -4..=4isize {
                    for cs in -4..=4isize {
                        let layout = Layout::strided(rows, cols, rs, cs).unwrap();
                        let mut seen = std::collections::HashSet::new();
                        let mut expected_injective = true;

                        for r in 0..rows {
                            for c in 0..cols {
                                let off = (r as isize) * rs + (c as isize) * cs;

                                if !seen.insert(off) {
                                    expected_injective = false;
                                }
                            }
                        }

                        assert_eq!(
                            layout.validate_injective().is_ok(),
                            expected_injective,
                            "mismatch for rows={rows}, cols={cols}, rs={rs}, cs={cs}"
                        );
                    }
                }
            }
        }
    }
}
