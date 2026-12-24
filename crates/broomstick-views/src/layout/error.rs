/// Dimension, indexing, and view construction errors.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ShapeError {
    /// The dimensions have an unrepresentable product.
    #[error("dimension product {rows} × {cols} overflows")]
    DimensionOverflow {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },

    /// The backing buffer could not grow to the requested size.
    #[error("could not reserve storage for {elements} elements")]
    AllocationFailed {
        /// Requested element capacity.
        elements: usize,
    },

    /// A slice has the wrong number of elements.
    #[error("expected {expected} elements, got {actual}")]
    LengthMismatch {
        /// Required element count.
        expected: usize,
        /// Supplied element count.
        actual: usize,
    },

    /// A matrix has unexpected dimensions.
    #[error("expected shape {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Required `(rows, columns)`.
        expected: (usize, usize),
        /// Supplied `(rows, columns)`.
        actual: (usize, usize),
    },

    /// A range is reversed or extends beyond the axis.
    #[error("slice {start}..{end} outside axis {axis} of length {len}")]
    InvalidSlice {
        /// Axis being indexed, with zero for rows and one for columns.
        axis: usize,
        /// Inclusive start of the requested range.
        start: usize,
        /// Exclusive end of the requested range.
        end: usize,
        /// Length of the axis.
        len: usize,
    },

    /// A slice step was zero.
    #[error("slice steps must be positive")]
    InvalidStep,

    /// An index falls outside the requested axis.
    #[error("index {index} outside axis {axis} of length {len}")]
    IndexOutOfBounds {
        /// Axis being indexed, with zero for rows and one for columns.
        axis: usize,
        /// Requested zero-based index.
        index: usize,
        /// Length of the axis.
        len: usize,
    },

    /// The shape fits, but the strides or backing storage are invalid.
    #[error("invalid layout ({0})")]
    Layout(#[from] LayoutError),
}

/// Errors specific to element offsets and physical storage.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    /// A leading dimension cannot accommodate the requested shape.
    #[error("leading dimension must be at least {minimum}, got {actual}")]
    InvalidLeadingDimension {
        /// Smallest acceptable leading dimension.
        minimum: usize,
        /// Supplied leading dimension.
        actual: usize,
    },

    /// The layout reaches outside the backing slice.
    #[error("view requires storage length {required}, got {actual}")]
    ViewOutOfBounds {
        /// Storage length needed for this layout.
        required: usize,
        /// Storage length available.
        actual: usize,
    },

    /// A stride or element offset is unrepresentable.
    #[error("view stride arithmetic overflows")]
    StrideOverflow,

    /// Two logical elements in an exclusive view would alias.
    #[error("mutable view elements overlap")]
    OverlappingElements,

    /// A layout based at the start of the buffer reaches a negative offset.
    #[error("layout needs an origin inside the buffer")]
    NegativeOffset,
}
