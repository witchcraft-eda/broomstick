use broomstick_core::Float as RealScalar;

/// Reason a unit vector cannot be formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NormalizeError {
    /// Every component was zero or the input was empty.
    #[error("cannot normalize an empty or zero vector")]
    Zero,
    /// A component was infinite or NaN.
    #[error("cannot normalize a vector with non-finite components")]
    NonFinite,
}

/// Scale before taking a Euclidean norm, preserving finite extreme magnitudes.
/// Shared by vectors, rotation axes, and quaternion construction.
///
/// # Errors
///
/// Rejects empty, all-zero or nonfinite inputs.
pub fn normalize<F: RealScalar, const N: usize>(values: [F; N]) -> Result<[F; N], NormalizeError> {
    let (scale, norm) = normalization_factors(values.into_iter())?;

    Ok(values.map(|value| (value / scale) / norm))
}

/// Shared by fixed and runtime vectors. Two passes avoid overflowing the norm
/// before normalization, without allocating a temporary component buffer.
///
/// # Errors
///
/// Rejects empty, all-zero or nonfinite inputs.
pub fn normalization_factors<F: RealScalar>(
    values: impl Iterator<Item = F> + Clone,
) -> Result<(F, F), NormalizeError> {
    let (scale, norm) =
        crate::reduction::norm_parts(|| values.clone(), crate::Accuracy::Compensated);

    if !scale.is_finite() {
        Err(NormalizeError::NonFinite)
    } else if scale == F::ZERO {
        Err(NormalizeError::Zero)
    } else {
        Ok((scale, norm))
    }
}
