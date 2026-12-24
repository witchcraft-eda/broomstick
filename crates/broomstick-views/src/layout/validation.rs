//! Bounds and aliasing checks for a signed layout and its backing storage.

use super::{Layout, LayoutError};

impl Layout {
    /// Inclusive `(min_offset, max_offset)` relative to logical origin `(0, 0)`.
    ///
    /// Returns `Ok((0, 0))` for empty layouts (after checking dimension product overflow).
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError::StrideOverflow`] if the signed span cannot fit in `isize`.
    pub fn offset_bounds(self) -> Result<(isize, isize), LayoutError> {
        if self.is_empty() {
            return Ok((0, 0));
        }

        let dr = isize::try_from(self.rows() - 1).map_err(|_| LayoutError::StrideOverflow)?;
        let dc = isize::try_from(self.cols() - 1).map_err(|_| LayoutError::StrideOverflow)?;
        let r_ext = dr
            .checked_mul(self.row_stride())
            .ok_or(LayoutError::StrideOverflow)?;
        let c_ext = dc
            .checked_mul(self.col_stride())
            .ok_or(LayoutError::StrideOverflow)?;

        let min_offset = r_ext
            .min(0)
            .checked_add(c_ext.min(0))
            .ok_or(LayoutError::StrideOverflow)?;

        let max_offset = r_ext
            .max(0)
            .checked_add(c_ext.max(0))
            .ok_or(LayoutError::StrideOverflow)?;

        // Either axis can be reversed independently. The largest displacement
        // from any new corner must still fit, even with opposite stride signs.
        max_offset
            .checked_sub(min_offset)
            .ok_or(LayoutError::StrideOverflow)?;

        Ok((min_offset, max_offset))
    }

    /// Validate that every logical element lies within `0..len` relative to `origin_idx`,
    /// and (when `mutable == true`) that the coordinate-to-offset mapping is injective.
    ///
    /// # Errors
    ///
    /// Rejects unreachable storage and, for mutable access, overlapping elements.
    pub fn validate_with_origin(
        self,
        origin_idx: usize,
        len: usize,
        mutable: bool,
    ) -> Result<(), LayoutError> {
        if self.is_empty() {
            if origin_idx > len {
                return Err(LayoutError::ViewOutOfBounds {
                    required: origin_idx,
                    actual: len,
                });
            }

            return Ok(());
        }

        let (min_offset, max_offset) = self.offset_bounds()?;

        let origin = origin_idx as i128;
        let lo = origin + (min_offset as i128);
        let hi = origin + (max_offset as i128);

        if lo < 0 {
            let needed = min_offset
                .unsigned_abs()
                .checked_add(1)
                .ok_or(LayoutError::StrideOverflow)?;

            let available = origin_idx.checked_add(1).map_or(len, |n| n.min(len));

            return Err(LayoutError::ViewOutOfBounds {
                required: needed,
                actual: available,
            });
        }

        let required_end = hi + 1;

        if required_end > (len as i128) {
            let required =
                usize::try_from(required_end).map_err(|_| LayoutError::StrideOverflow)?;

            return Err(LayoutError::ViewOutOfBounds {
                required,
                actual: len,
            });
        }

        if mutable {
            self.validate_injective()?;
        }

        Ok(())
    }

    /// Validate against a backing slice starting at `origin_idx = 0`.
    ///
    /// # Errors
    ///
    /// Rejects unreachable storage and, for mutable access, overlapping elements.
    #[inline]
    pub fn validate(self, len: usize, mutable: bool) -> Result<(), LayoutError> {
        self.validate_with_origin(0, len, mutable)
    }

    /// Verify that no two distinct `(r, c)` coordinates map to the same offset.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError::OverlappingElements`] on the first detected collision.
    pub fn validate_injective(self) -> Result<(), LayoutError> {
        if self.is_empty() {
            return Ok(());
        }

        if (self.rows() > 1 && self.row_stride() == 0)
            || (self.cols() > 1 && self.col_stride() == 0)
        {
            return Err(LayoutError::OverlappingElements);
        }

        if self.rows() > 1 && self.cols() > 1 {
            let ar = self.row_stride().unsigned_abs();
            let ac = self.col_stride().unsigned_abs();
            let g = gcd(ar, ac);

            // A collision requires |dr| * |rs| == |dc| * |cs| with 1 <= |dr| < rows,
            // 1 <= |dc| < cols (signs can be chosen to cancel regardless of stride signs).
            // Smallest positive solution is |dr| = |cs|/g, |dc| = |rs|/g.
            if self.rows() > ac / g && self.cols() > ar / g {
                return Err(LayoutError::OverlappingElements);
            }
        }

        Ok(())
    }

    /// Minimum backing slice length starting at `origin = 0` for non-negative strides.
    ///
    /// # Errors
    ///
    /// Rejects layouts that reach before the origin or exceed the addressable span.
    pub fn required_span(self) -> Result<usize, LayoutError> {
        if self.is_empty() {
            return Ok(0);
        }

        let (min_offset, max_offset) = self.offset_bounds()?;

        if min_offset < 0 {
            return Err(LayoutError::NegativeOffset);
        }

        (max_offset as usize)
            .checked_add(1)
            .ok_or(LayoutError::StrideOverflow)
    }
}

#[inline]
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }

    a
}
