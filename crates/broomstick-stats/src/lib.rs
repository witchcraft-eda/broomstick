#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod acquisition;
pub mod confidence;
pub mod discrete;
mod distributions;
pub mod extreme;
#[cfg(feature = "alloc")]
pub mod mcmc;
#[cfg(feature = "alloc")]
pub mod multivariate;
pub mod order_stats;
#[cfg(feature = "alloc")]
pub mod pce;
pub mod qmc;
#[cfg(feature = "alloc")]
pub mod rare_event;
#[cfg(feature = "alloc")]
pub mod reliability;
pub mod rng;
#[cfg(feature = "alloc")]
pub mod sensitivity;
pub mod stochastic;
pub mod streaming;
#[cfg(feature = "alloc")]
pub mod transport;
#[cfg(feature = "alloc")]
pub mod viz;

pub use acquisition::{
    AcquisitionValue, ConstraintSense, ConstraintSpec, ObjectiveSense, bichon_eff,
    bichon_eff_scaled, echard_u, expected_improvement, log_expected_improvement,
    probability_of_improvement, ucb,
};
#[cfg(feature = "alloc")]
pub use acquisition::{
    ActiveLearningCriterion, AkMcsStatus, AkSsLevelSelection, ConstrainedAcquisitionValue,
    Ehvi2dCache, Ehvi3dCache, EhviValue, QnehviWorkspace, ak_mcs_status,
    ak_mcs_status_with_criterion, ak_ss_select_level, constrained_expected_improvement, ehvi_2d,
    ehvi_3d, hypervolume_2d, hypervolume_3d, log_constrained_expected_improvement, qnehvi,
    select_ak_mcs_batch,
};
pub use confidence::{
    ConfidenceInterval, agresti_coull_interval, clopper_pearson, sample_size_binomial_margin,
    sample_size_cpk, sample_size_zero_failures, wilson_interval,
};
pub use discrete::{Binomial, DiscreteDistribution, Geometric, NegativeBinomial, Poisson};
pub use distributions::{
    Beta, Cauchy, ChiSquared, ContinuousDistribution, Exponential, FDist, Gamma, Laplace,
    LogNormal, Normal, StudentT, Uniform, Weibull,
};
pub use extreme::{Gev, Gpd};
#[cfg(feature = "alloc")]
pub use extreme::{PotFit, fit_pot_mle, fit_pot_pwm};
#[cfg(feature = "alloc")]
pub use mcmc::{
    HmcConfig, MassMatrix, MassMatrixAdaptation, McmcSampleReport, NutsConfig, NutsStepInfo,
    NutsWorkspace, effective_sample_size, hmc_sample, nuts_sample, nuts_step_with_workspace,
    split_rhat,
};
#[cfg(feature = "differentiation")]
pub use mcmc::{hmc_sample_tape, nuts_sample_tape};
#[cfg(feature = "alloc")]
pub use multivariate::{
    CorrelationFactor, GaussianCopula, MultivariateNormal, MultivariateStudentT, StudentTCopula,
    kendall_to_pearson, nearest_psd_correlation, sample_correlated_qmc_into, spearman_to_pearson,
};
#[cfg(feature = "alloc")]
pub use order_stats::{
    AndersonDarlingResult, KsTestResult, anderson_darling_normal, average_ranks, kendall_tau_b,
    ks_test_normal, quantile_unsorted, spearman_correlation,
};
pub use order_stats::{P2Quantile, quantile_sorted};
#[cfg(feature = "alloc")]
pub use pce::{
    DistributionSpec, PceBasis, PceModel, SparsePce, SparsePceDesign, SparsePceMethod,
    SparsePceOptions, SparsePceWorkspace, SparseTruncation, TruncationScheme, WienerAskeyFamily,
};
pub use qmc::OwenSobolFixed;
#[cfg(feature = "alloc")]
pub use qmc::{OwenSobol, RandomizedQmcEstimate, owen_sobol_integrate};
#[cfg(feature = "alloc")]
pub use rare_event::{
    ImportanceSamplingOptions, LineSamplingOptions, RareEventReport, SubsetOptions,
    adaptive_importance_sampling, importance_sampling, line_sampling, subset_simulation,
};
#[cfg(feature = "alloc")]
pub use reliability::{
    FormOptions, FormReport, SormReport, form_hlrf, form_ihlrf, form_ihlrf_independent,
    sorm_breitung, sorm_breitung_fd, u_to_x_independent,
};
pub use rng::{
    Philox4x32, Philox4x64, RngCore, Sfc64, SplitMix64, Ziggurat, fill_exponential_f64,
    fill_normal_f64, philox4x32_10, philox4x64_10, sample_exponential, sample_normal,
};
#[cfg(feature = "alloc")]
pub use sensitivity::{
    MorrisOptions, MorrisReport, ParetoEntry, RegressionSensitivityReport, SobolOptions,
    SobolSensitivityReport, morris_screening, sobol_indices, sobol_indices_from_samples,
    src_coefficients, srrc_coefficients,
};
pub use stochastic::{
    BridgeNode, BrownianBridge, BrownianBridgeQueue, KasdinFilter, VossMcCartney,
};
#[cfg(feature = "alloc")]
pub use streaming::TDigest;
pub use streaming::{AllanDeviation, AllanPoint, DualDirac, OnlineHigherMoments};
#[cfg(feature = "alloc")]
pub use transport::{
    CusumAlarm, CusumConfig, CusumDirection, CusumResult, PeltCost, PeltOptions, PeltResult,
    SinkhornOptions, SinkhornResult, cusum_detect, pelt_changepoints, sinkhorn_cost_matrix,
    sinkhorn_divergence, sinkhorn_wasserstein, wasserstein_1d, wasserstein_1d_weighted,
};
#[cfg(feature = "alloc")]
pub use viz::{
    ContourLevel, ContourPolyline, EcdfPoint, KdeBandwidth, KdeResult, QqDistribution,
    QqPlotResult, QqPoint, ecdf_bands, kde_1d, kde_1d_at, marching_squares_contours,
    qq_plot_points, select_kde_bandwidth,
};

/// Errors produced by distribution constructors, quantile inversion, and QMC generators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StatsError {
    /// A distribution parameter was outside its mathematical domain (e.g. non-positive scale or df).
    #[error("invalid distribution parameter")]
    InvalidParameter,
    /// A probability argument was outside `[0, 1]` or non-finite.
    #[error("probability must lie in [0, 1]")]
    InvalidProbability,
    /// Requested dimensionality was zero or exceeded the supported table limit.
    #[error("requested dimension {requested} is outside 1..={max}")]
    InvalidDimension {
        /// Requested dimensionality.
        requested: usize,
        /// Maximum supported dimensionality.
        max: usize,
    },
    /// Sample count was zero when at least one sample is required.
    #[error("sample count must be at least 1")]
    InvalidSampleCount,
    /// Output or scratch buffer did not match the required length.
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Expected buffer length.
        expected: usize,
        /// Actual buffer length supplied.
        actual: usize,
    },
}

/// Alias for [`StatsError`], matching the uniform `broomstick::<module>::Error` convention.
pub type Error = StatsError;

#[cfg(test)]
mod tests {
    use super::qmc::{Halton, SobolFixed, lhs_into};
    use super::*;

    #[test]
    fn distributions_and_qmc_work_in_no_std_and_miri() {
        let n = Normal::standard();
        assert!((n.cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((n.sf(0.0) - 0.5).abs() < 1e-15);
        assert!((n.quantile(0.975).unwrap() - 1.959_963_984_540_054).abs() < 1e-12);

        let t = StudentT::new(5.0).unwrap();
        let q = t.quantile(0.95).unwrap();
        assert!((t.cdf(q) - 0.95).abs() < 1e-12);

        let c2 = ChiSquared::new(4.0).unwrap();
        let qc = c2.quantile(0.9).unwrap();
        assert!((c2.cdf(qc) - 0.9).abs() < 1e-12);

        let f = FDist::new(3.0, 8.0).unwrap();
        let qf = f.quantile(0.95).unwrap();
        assert!((f.cdf(qf) - 0.95).abs() < 1e-12);

        let mut sobol = SobolFixed::<4>::with_scramble(99).unwrap();
        let p0 = sobol.next_point();
        let p1 = sobol.next_point();
        assert_ne!(p0, p1);
        assert!(p0.iter().all(|&v| (0.0..1.0).contains(&v)));

        let mut halton = Halton::new(3).unwrap();
        let mut hp = [0.0_f64; 3];
        halton.next_into(&mut hp).unwrap();
        assert_eq!(hp[0], 0.5);

        let mut perm = [0_usize; 8];
        let mut lhs = [0.0_f64; 24];
        lhs_into(8, 3, 7, true, &mut perm, &mut lhs).unwrap();
        assert!(lhs.iter().all(|&v| (0.0..1.0).contains(&v)));
    }
}
