//! Integration tests for BS38 special functions:
//! - Complete Fermi–Dirac integrals (`fermi_dirac_m1_2`, `fermi_dirac_1_2`,
//!   `fermi_dirac_3_2`, `fermi_dirac_5_2`) and inverse `inv_fermi_dirac_1_2`
//! - Real dilogarithm (`dilog`, `polylog2`)
//! - Debye functions (`debye_1`, `debye_3`)
//!
//! Verifies `< 1e-14` relative error (`<= 2 ULP`) against 55-digit reference
//! tables across the entire real domain, exact analytical identities, edge
//! cases (`NaN`, `±∞`, `0`), `f32` wrappers, and strictly zero heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_core::special::{
    debye_1, debye_3, dilog, fermi_dirac_1_2, fermi_dirac_3_2, fermi_dirac_5_2, fermi_dirac_m1_2,
    inv_fermi_dirac_1_2, polylog2,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates directly to `System` allocator while counting allocations
// on the current thread so parallel test threads do not interfere.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwards to global `System` allocator with identical pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }

    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }

    if a == 0.0 && b == 0.0 {
        return 0;
    }

    if a.is_infinite() || b.is_infinite() {
        return if a == b { 0 } else { u64::MAX };
    }

    if a.is_sign_negative() != b.is_sign_negative() {
        return u64::MAX;
    }

    a.to_bits().abs_diff(b.to_bits())
}

/// 55-digit reference values rounded to exact `f64`: `(x, F_{-1/2}, F_{1/2}, F_{3/2}, F_{5/2})`
/// covering `[-700, 1e6]` including every Chebyshev subinterval interior and crossover boundary.
const FD_REFS: [(f64, f64, f64, f64, f64); 52] = [
    (
        -700.0,
        9.859_676_543_759_77e-305,
        9.859_676_543_759_77e-305,
        9.859_676_543_759_77e-305,
        9.859_676_543_759_77e-305,
    ),
    (
        -500.0,
        7.124_576_406_741_286e-218,
        7.124_576_406_741_286e-218,
        7.124_576_406_741_286e-218,
        7.124_576_406_741_286e-218,
    ),
    (
        -100.0,
        3.720_075_976_020_836e-44,
        3.720_075_976_020_836e-44,
        3.720_075_976_020_836e-44,
        3.720_075_976_020_836e-44,
    ),
    (
        -40.5,
        2.576_757_109_154_981e-18,
        2.576_757_109_154_981e-18,
        2.576_757_109_154_981e-18,
        2.576_757_109_154_981e-18,
    ),
    (
        -40.0,
        4.248_354_255_291_589e-18,
        4.248_354_255_291_589e-18,
        4.248_354_255_291_589e-18,
        4.248_354_255_291_589e-18,
    ),
    (
        -39.5,
        7.004_352_026_168_645e-18,
        7.004_352_026_168_645e-18,
        7.004_352_026_168_645e-18,
        7.004_352_026_168_645e-18,
    ),
    (
        -20.0,
        2.061_153_619_434_518e-9,
        2.061_153_620_936_537_7e-9,
        2.061_153_621_687_547_8e-9,
        2.061_153_622_063_052_6e-9,
    ),
    (
        -10.0,
        4.539_847_236_080_549_4e-5,
        4.539_920_105_264_133e-5,
        4.539_956_540_456_176e-5,
        4.539_974_758_252_285_4e-5,
    ),
    (
        -4.01,
        0.017_904_273_692_366_773,
        0.018_018_273_967_908_775,
        0.018_075_646_678_135_434,
        0.018_104_458_041_374_966,
    ),
    (
        -4.0,
        0.018_081_922_991_399_386,
        0.018_198_203_508_367_11,
        0.018_256_727_585_108_27,
        0.018_286_118_413_280_75,
    ),
    (
        -3.99,
        0.018_261_312_088_337_905,
        0.018_379_918_227_046_68,
        0.018_439_616_698_878_503,
        0.018_469_598_620_413_79,
    ),
    (
        -3.1,
        0.043_664_982_438_877_065,
        0.044_348_786_135_101_82,
        0.044_696_185_740_679_094,
        0.044_871_747_800_613_274,
    ),
    (
        -2.01,
        0.122_538_880_933_394_57,
        0.128_067_498_627_167_46,
        0.130_959_961_581_534_8,
        0.132_450_905_585_249_47,
    ),
    (
        -2.0,
        0.123_665_621_801_209_95,
        0.129_298_513_320_075_58,
        0.132_246_782_251_772_36,
        0.133_766_929_045_973_3,
    ),
    (
        -1.99,
        0.124_801_778_438_384_84,
        0.130_540_842_449_077_13,
        0.133_545_969_562_654_74,
        0.135_095_882_452_315_8,
    ),
    (
        -1.1,
        0.271_080_122_704_504_93,
        0.299_551_960_399_683_07,
        0.315_326_561_277_617_93,
        0.323_782_608_032_756_7,
    ),
    (
        -0.01,
        0.601_103_543_939_122_8,
        0.759_117_023_615_156_8,
        0.859_578_600_396_822_4,
        0.918_919_735_576_894_9,
    ),
    (
        0.0,
        0.604_898_643_421_630_4,
        0.765_147_024_625_408,
        0.867_199_889_012_184_1,
        0.927_553_577_773_948_1,
    ),
    (
        0.01,
        0.608_705_610_911_170_9,
        0.771_215_036_043_719_5,
        0.874_881_667_590_788_4,
        0.936_263_934_990_217_5,
    ),
    (
        1.1,
        1.071_666_044_692_168,
        1.680_576_463_898_668_7,
        2.165_031_835_327_34,
        2.503_110_015_998_747_6,
    ),
    (
        1.99,
        1.460_110_425_627_478_4,
        2.809_099_247_915_289_4,
        4.137_250_392_109_77,
        5.233_108_510_211_363,
    ),
    (
        2.0,
        1.464_294_589_087_629,
        2.823_721_277_401_584_3,
        4.165_414_459_868_321,
        5.274_621_712_621,
    ),
    (
        2.01,
        1.468_473_443_619_086_5,
        2.838_385_122_000_545,
        4.193_724_957_041_541,
        5.316_417_287_506_837,
    ),
    (
        3.3,
        1.958_766_963_724_446_7,
        5.059_512_618_405_963,
        9.219_880_199_813_652,
        13.659_883_238_142_276,
    ),
    (
        4.99,
        2.470_297_389_235_924,
        8.819_492_467_460_407,
        20.826_148_918_367_72,
        38.153_042_858_382_925,
    ),
    (
        5.0,
        2.472_987_622_482_944,
        8.844_208_895_242_954,
        20.914_467_402_762_63,
        38.361_745_734_018_335,
    ),
    (
        5.01,
        2.475_674_592_322_914_4,
        8.868_952_209_032_045,
        21.003_033_185_892_59,
        38.571_333_030_767_33,
    ),
    (
        7.1,
        2.979_161_592_645_913_6,
        14.587_334_298_651_237,
        45.331_968_947_102_574,
        105.808_560_484_786_7,
    ),
    (
        8.99,
        3.364_830_292_524_465,
        20.590_360_332_047_11,
        78.460_191_570_608_86,
        221.004_728_874_711_13,
    ),
    (
        9.0,
        3.366_745_419_377_590_3,
        20.624_018_211_567_954,
        78.666_263_447_367_54,
        221.790_360_869_318_68,
    ),
    (
        9.01,
        3.368_659_393_739_231,
        20.657_695_236_593_025,
        78.872_671_998_658_56,
        222.578_055_265_906_95,
    ),
    (
        11.7,
        3.847_626_538_023_825,
        30.378_452_698_942_85,
        147.227_760_339_406_44,
        520.819_651_974_555_7,
    ),
    (
        13.99,
        4.211_415_443_040_657,
        39.612_474_505_567_38,
        227.208_463_148_531_48,
        945.513_222_943_745_1,
    ),
    (
        14.0,
        4.212_933_653_105_178,
        39.654_596_251_512_96,
        227.604_798_489_665_14,
        947.787_288_900_921_5,
    ),
    (
        14.01,
        4.214_451_305_655_398,
        39.696_733_176_771_104,
        228.001_555_124_159_47,
        950.065_320_317_849_6,
    ),
    (
        17.3,
        4.686_750_090_362_478,
        54.353_159_431_611_3,
        382.287_862_493_487_2,
        1_940.768_680_388_226_6,
    ),
    (
        19.99,
        5.039_752_784_653_833,
        67.441_108_364_930_78,
        545.888_346_973_375,
        3_181.272_840_466_102_5,
    ),
    (
        20.0,
        5.041_018_507_535_329,
        67.491_512_221_658_92,
        546.563_010_065_760_2,
        3_186.735_096_831_265_8,
    ),
    (
        20.01,
        5.042_283_909_915_745,
        67.541_928_734_013_15,
        547.238_177_259_993_6,
        3_192.204_102_347_757_3,
    ),
    (
        24.2,
        5.546_964_140_398_87,
        89.743_320_305_845_61,
        876.012_765_400_438_2,
        6_141.429_061_426_159,
    ),
    (
        27.99,
        5.966_603_789_149_197,
        111.571_241_313_056_83,
        1_257.001_683_013_262_2,
        10_157.360_914_645_455,
    ),
    (
        28.0,
        5.967_671_803_343_085,
        111.630_912_691_179_29,
        1_258.117_693_774_383_3,
        10_169.936_511_032_132,
    ),
    (
        28.01,
        5.968_739_625_606_389,
        111.690_594_748_483_93,
        1_259.234_301_302_683,
        10_182.523_270_510_166,
    ),
    (
        34.1,
        6.586_854_229_783_918,
        149.953_373_406_339_32,
        2_054.030_728_903_640_5,
        20_153.138_334_999_334,
    ),
    (
        39.99,
        7.133_764_423_275_122,
        190.382_048_267_311_86,
        3_054.737_929_966_872_3,
        35_081.570_003_877_68,
    ),
    (
        40.0,
        7.134_657_233_550_764,
        190.453_390_375_689_28,
        3_056.642_107_152_647,
        35_112.126_903_468_76,
    ),
    (
        40.01,
        7.135_549_931_883_76,
        190.524_741_411_609_74,
        3_058.546_997_804_144,
        35_142.702_848_398_95,
    ),
    (
        50.0,
        7.977_530_858_581_87,
        266.092_812_521_362_6,
        5_332.353_566_687_146,
        76_426.646_127_832_66,
    ),
    (
        100.0,
        11.283_327_442_927_68,
        752.345_591_552_196_1,
        30_108.671_681_354_87,
        860_954.973_735_277_7,
    ),
    (
        1_000.0,
        35.682_467_649_159_37,
        23_788.350_896_394_342,
        9_515_387.314_795_313,
        2_718_704_450.106_143,
    ),
    (
        10_000.0,
        112.837_916_245_523_9,
        752_252.787_344_221_8,
        3_009_011_297.865_633,
        8_597_175_843_848.232,
    ),
    (
        1_000_000.0,
        1_128.379_167_095_048_6,
        752_252_778.064_603_1,
        300_901_111_227_326.1,
        8.597_174_606_565_741e19,
    ),
];

/// 55-digit reference values rounded to exact `f64` for `inv_fermi_dirac_1_2(y)`
/// across `y in [1e-200, 1e100]`, including the zero-crossing neighborhood `y ≈ F_{1/2}(0)`.
const INV_FD12_REFS: [(f64, f64); 19] = [
    (1.0e-200, -460.517_018_598_809_16),
    (1.0e-50, -115.129_254_649_702_29),
    (1.0e-15, -34.538_776_394_910_684),
    (1.0e-6, -13.815_510_204_410_888),
    (0.01, -4.601_635_146_942_79),
    (0.1, -2.267_279_106_887_803),
    (0.5, -0.517_589_732_938_931_6),
    (0.759_117_023_615_156_8, -0.010_000_000_000_000_012),
    (0.765_147_024_625_408, 1.853_209_091_490_042_5e-17),
    (0.771_215_036_043_719_5, 0.010_000_000_000_000_02),
    (1.0, 0.348_747_361_103_642_8),
    (2.0, 1.381_573_058_774_354),
    (5.0, 3.269_536_028_074_701_2),
    (25.0, 10.255_980_419_725_972),
    (190.453_390_375_689_28, 40.0),
    (1_000.0, 120.892_592_957_479_2),
    (1_000_000.0, 12_089.939_587_094_477),
    (1.0e20, 26_046_985_393_390.227),
    (1.0e100, 5.611_652_890_227_367_6e66),
];

/// 55-digit reference values rounded to exact `f64` for `Li_2(x)`.
const DILOG_REFS: [(f64, f64); 21] = [
    (-1_000_000.0, -97.079_099_055_459_64),
    (-1_000.0, -25.502_475_813_889_97),
    (-100.0, -12.238_755_177_314_939),
    (-10.0, -4.198_277_886_858_103),
    (-2.5, -1.698_895_841_995_014_2),
    (-1.5, -1.147_380_660_375_570_7),
    (-1.0, -0.822_467_033_424_113_2),
    (-0.75, -0.642_761_268_839_978_9),
    (-0.5, -0.448_414_206_923_646_2),
    (-0.1, -0.097_605_235_229_321_59),
    (-1.0e-6, -9.999_997_500_001_11e-7),
    (0.0, 0.0),
    (1.0e-6, 1.000_000_250_000_111_2e-6),
    (0.1, 0.102_617_791_099_391_13),
    (0.25, 0.267_652_639_082_732_6),
    (0.5, 0.582_240_526_465_012_5),
    (0.75, 0.978_469_392_930_306_1),
    (0.9, 1.299_714_723_004_958_8),
    (0.99, 1.588_625_448_076_375_3),
    (0.999_999, 1.644_919_251_330_510_6),
    (1.0, 1.644_934_066_848_226_4),
];

/// 55-digit reference values rounded to exact `f64`: `(x, D_1(x), D_3(x))`.
const DEBYE_REFS: [(f64, f64, f64); 19] = [
    (0.0, 1.0, 1.0),
    (1.0e-8, 0.999_999_997_5, 0.999_999_996_25),
    (1.0e-4, 0.999_975_000_277_777_7, 0.999_962_500_5),
    (0.01, 0.997_502_777_775, 0.996_254_999_994_047_7),
    (0.1, 0.975_277_750_004_723_2, 0.962_999_940_487_211_2),
    (0.5, 0.881_927_156_790_605_5, 0.824_962_968_976_233_7),
    (1.0, 0.777_504_634_112_248_2, 0.674_415_564_077_814_7),
    (1.5, 0.686_145_310_789_402, 0.547_106_651_412_862_9),
    (1.99, 0.608_419_056_180_699_5, 0.443_053_675_377_503_95),
    (2.0, 0.606_947_284_609_810_1, 0.441_128_473_727_624_2),
    (2.01, 0.605_479_932_977_968_1, 0.439_210_873_053_393_74),
    (3.0, 0.480_435_219_573_042_86, 0.283_579_828_143_422_5),
    (5.0, 0.320_876_197_700_146_14, 0.117_597_411_799_933_97),
    (10.0, 0.164_443_465_679_946_03, 0.019_295_765_690_345_49),
    (20.0, 0.082_246_701_178_200_02, 0.002_435_220_067_480_548),
    (50.0, 0.032_898_681_336_964_53, 0.000_155_854_545_654_403_9),
    (100.0, 0.016_449_340_668_482_266, 1.948_181_820_680_048_8e-5),
    (
        1_000.0,
        0.001_644_934_066_848_226_4,
        1.948_181_820_680_048_7e-8,
    ),
    (
        1_000_000.0,
        1.644_934_066_848_226_4e-6,
        1.948_181_820_680_048_8e-17,
    ),
];

#[test]
fn fermi_dirac_reference_accuracy_and_zero_allocs() {
    let mut max_ulp = [0_u64; 4];
    let mut max_rel = [0.0_f64; 4];

    let before = alloc_count();

    for &(x, r_m12, r_12, r_32, r_52) in &FD_REFS {
        let got = [
            fermi_dirac_m1_2(x),
            fermi_dirac_1_2(x),
            fermi_dirac_3_2(x),
            fermi_dirac_5_2(x),
        ];
        let refs = [r_m12, r_12, r_32, r_52];

        for k in 0..4 {
            let ulp = ulp_diff_f64(got[k], refs[k]);
            let rel = (got[k] - refs[k]).abs() / refs[k].abs();

            max_ulp[k] = max_ulp[k].max(ulp);
            max_rel[k] = max_rel[k].max(rel);

            assert!(
                rel < 1.0e-14 && ulp <= 2,
                "F_{k}({x}): got={:e} ref={:e} rel={rel:e} ulp={ulp}",
                got[k],
                refs[k]
            );
        }
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "Fermi-Dirac evaluations must allocate 0 times"
    );

    println!(
        "Fermi-Dirac 52-pt audit [-700, 1e6]: F_-1/2 max_ulp={} ({:.3e}), F_1/2 max_ulp={} ({:.3e}), F_3/2 max_ulp={} ({:.3e}), F_5/2 max_ulp={} ({:.3e})",
        max_ulp[0],
        max_rel[0],
        max_ulp[1],
        max_rel[1],
        max_ulp[2],
        max_rel[2],
        max_ulp[3],
        max_rel[3]
    );

    // Continuity across regime boundaries x = -40, -4, -2, 0, 2, 5, 9, 14, 20, 28, 40.
    for &b in &[
        -40.0_f64, -4.0, -2.0, 0.0, 2.0, 5.0, 9.0, 14.0, 20.0, 28.0, 40.0,
    ] {
        let lo = b.next_down();
        let hi = b.next_up();

        for f in [
            fermi_dirac_m1_2::<f64>,
            fermi_dirac_1_2::<f64>,
            fermi_dirac_3_2::<f64>,
            fermi_dirac_5_2::<f64>,
        ] {
            let v_lo = f(lo);
            let v_mid = f(b);
            let v_hi = f(hi);

            assert!(
                v_lo <= v_mid && v_mid <= v_hi,
                "non-monotone at boundary {b}"
            );
            assert!((v_hi - v_lo).abs() <= 1.0e-13 * v_mid.abs());
        }
    }

    // Verify large-x asymptotic up to x = 1e6 without overflow/loss of precision.
    let x_big = 1.0e6_f64;
    let sqrt_pi = core::f64::consts::PI.sqrt();
    let asym_m12 = (2.0 / sqrt_pi) * x_big.sqrt();
    let asym_12 = (4.0 / (3.0 * sqrt_pi)) * x_big * x_big.sqrt();
    let asym_32 = (8.0 / (15.0 * sqrt_pi)) * x_big * x_big * x_big.sqrt();
    let asym_52 = (16.0 / (105.0 * sqrt_pi)) * x_big * x_big * x_big * x_big.sqrt();

    assert!((fermi_dirac_m1_2(x_big) - asym_m12).abs() / asym_m12 < 1.0e-11);
    assert!((fermi_dirac_1_2(x_big) - asym_12).abs() / asym_12 < 1.0e-11);
    assert!((fermi_dirac_3_2(x_big) - asym_32).abs() / asym_32 < 1.0e-10);
    assert!((fermi_dirac_5_2(x_big) - asym_52).abs() / asym_52 < 1.0e-10);
}

#[test]
fn fermi_dirac_derivative_identities_inverse_and_edge_cases() {
    // 1. Exact derivative identity F'_j(x) = F_{j-1}(x) verified via central finite differences.
    let xs = [-15.0_f64, -4.5, -1.25, 0.0, 1.75, 8.5, 35.0, 45.0, 200.0];

    for &x in &xs {
        let h = 1.0e-6 * x.abs().max(1.0);

        let d_12 = (fermi_dirac_1_2(x + h) - fermi_dirac_1_2(x - h)) / (2.0 * h);
        let ref_m12 = fermi_dirac_m1_2(x);
        assert!(
            (d_12 - ref_m12).abs() <= 1.0e-8 * ref_m12.abs(),
            "F'_{{1/2}}({x}) != F_{{-1/2}}({x}): {d_12:e} vs {ref_m12:e}"
        );

        let d_32 = (fermi_dirac_3_2(x + h) - fermi_dirac_3_2(x - h)) / (2.0 * h);
        let ref_12 = fermi_dirac_1_2(x);
        assert!(
            (d_32 - ref_12).abs() <= 1.0e-8 * ref_12.abs(),
            "F'_{{3/2}}({x}) != F_{{1/2}}({x}): {d_32:e} vs {ref_12:e}"
        );

        let d_52 = (fermi_dirac_5_2(x + h) - fermi_dirac_5_2(x - h)) / (2.0 * h);
        let ref_32 = fermi_dirac_3_2(x);
        assert!(
            (d_52 - ref_32).abs() <= 1.0e-8 * ref_32.abs(),
            "F'_{{5/2}}({x}) != F_{{3/2}}({x}): {d_52:e} vs {ref_32:e}"
        );
    }

    // 2. Inverse F_{1/2}^{-1}(y) against 55-digit reference table, round-trip, and zero allocations!
    let mut inv_max_ulp = 0_u64;
    let mut inv_max_rel = 0.0_f64;

    let before = alloc_count();

    for &(y, x_exact) in &INV_FD12_REFS {
        let x_got = inv_fermi_dirac_1_2(y);

        if x_exact.abs() < 1.0e-12 {
            // Right at y = round_f64(F_{1/2}(0)), exact root is O(1e-17).
            assert!(
                (x_got - x_exact).abs() < 5.0e-16,
                "inv near zero crossing y={y:e}: got={x_got:e} exact={x_exact:e}"
            );
        } else {
            let rel = (x_got - x_exact).abs() / x_exact.abs();
            let ulp = ulp_diff_f64(x_got, x_exact);

            inv_max_ulp = inv_max_ulp.max(ulp);
            inv_max_rel = inv_max_rel.max(rel);

            assert!(
                rel < 1.0e-14 && ulp <= 2,
                "inv_fermi_dirac_1_2({y:e}): got={x_got:e} exact={x_exact:e} rel={rel:e} ulp={ulp}"
            );
        }
    }

    for &(x_true, _, y_true, _, _) in &FD_REFS {
        let x_rec = inv_fermi_dirac_1_2(y_true);
        let y_rec = fermi_dirac_1_2(x_rec);

        // Round-trip error respects exact condition number kappa_inv = y / (|x| * F_{-1/2}(x)).
        let abs_err = (x_rec - x_true).abs();
        let scale = x_true.abs().max(1.0);
        assert!(
            abs_err <= 2.0e-14 * scale,
            "inv_fermi_dirac_1_2 round-trip at x={x_true:e}: got={x_rec:e} err={abs_err:e}"
        );

        let rel_y = (y_rec - y_true).abs() / y_true.abs();
        let fwd_bound = x_true.abs().max(2.0) * 2.0 * f64::EPSILON;
        assert!(
            rel_y <= fwd_bound,
            "round-trip F(F^-1({y_true:e})): rel={rel_y:e} bound={fwd_bound:e}"
        );
    }

    // Extreme tiny and huge y values for inv_fermi_dirac_1_2 (including 1e-300 and 1e100).
    for &y in &[
        1.0e-300_f64,
        1.0e-100,
        1.0e-20,
        1.0e-8,
        0.5,
        1.5,
        10.0,
        1.0e6,
        1.0e30,
        1.0e100,
    ] {
        let x = inv_fermi_dirac_1_2(y);
        assert!(x.is_finite());

        if y < 1.0e-16 {
            assert!(
                ulp_diff_f64(x, y.ln()) <= 1,
                "inv tiny y={y:e}: got={x:e} ln(y)={:e}",
                y.ln()
            );
        }

        let y_back = fermi_dirac_1_2(x);
        let rel = (y_back - y).abs() / y;
        // Forward evaluation amplifies 0.5 ULP rounding of x by the exact condition number
        // kappa = |x * F_{-1/2}(x) / F_{1/2}(x)| <= max(1.5, |x|).
        let cond_bound = x.abs().max(2.0) * 2.0 * f64::EPSILON;
        assert!(
            rel <= cond_bound,
            "inv extreme y={y:e}: x={x:e}, y_back={y_back:e}, rel={rel:e}, bound={cond_bound:e}"
        );
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "inv_fermi_dirac_1_2 must allocate 0 times"
    );

    println!(
        "inv_fermi_dirac_1_2 19-pt audit [1e-200, 1e100]: max_ulp={inv_max_ulp} (max_rel={inv_max_rel:.3e})"
    );

    // 3. Edge cases (NaN, ±inf, negative y for inverse) and f32 wrappers.
    assert!(fermi_dirac_m1_2(f64::NAN).is_nan());
    assert!(fermi_dirac_1_2(f64::NAN).is_nan());
    assert!(fermi_dirac_3_2(f64::NAN).is_nan());
    assert!(fermi_dirac_5_2(f64::NAN).is_nan());
    assert_eq!(fermi_dirac_1_2(f64::NEG_INFINITY), 0.0);
    assert_eq!(fermi_dirac_1_2(f64::INFINITY), f64::INFINITY);
    assert_eq!(fermi_dirac_m1_2(-800.0_f64), 0.0);

    assert!(inv_fermi_dirac_1_2(f64::NAN).is_nan());
    assert!(inv_fermi_dirac_1_2(-1.0_f64).is_nan());
    assert_eq!(inv_fermi_dirac_1_2(0.0_f64), f64::NEG_INFINITY);
    assert_eq!(inv_fermi_dirac_1_2(f64::INFINITY), f64::INFINITY);

    assert!((fermi_dirac_1_2(1.0_f32) - 1.575_640_8_f32).abs() < 1.0e-6);
    assert!((inv_fermi_dirac_1_2(1.575_640_8_f32) - 1.0_f32).abs() < 1.0e-5);
}

#[test]
fn dilog_reference_identities_edges_and_zero_allocs() {
    let mut max_ulp = 0_u64;
    let mut max_rel = 0.0_f64;
    let before = alloc_count();

    for &(x, expected) in &DILOG_REFS {
        let got = dilog(x);
        let got_alias = polylog2(x);

        assert_eq!(got.to_bits(), got_alias.to_bits());

        let ulp = ulp_diff_f64(got, expected);

        if expected == 0.0 {
            assert_eq!(got, 0.0);
        } else {
            let rel = (got - expected).abs() / expected.abs();
            max_ulp = max_ulp.max(ulp);
            max_rel = max_rel.max(rel);

            assert!(
                rel < 1.0e-14 && ulp <= 2,
                "dilog({x:e}): got={got:e} expected={expected:e} rel={rel:e} ulp={ulp}"
            );
        }
    }

    // Exact Euler reflection: Li_2(x) + Li_2(1 - x) = pi^2 / 6 - ln(x) * ln(1 - x).
    let pi2_6 = core::f64::consts::PI * core::f64::consts::PI / 6.0;

    for &x in &[0.01_f64, 0.13, 0.37, 0.5, 0.63, 0.89, 0.999] {
        let lhs = dilog(x) + dilog(1.0 - x);
        let rhs = pi2_6 - x.ln() * (1.0 - x).ln();

        assert!((lhs - rhs).abs() <= 2.0e-15 * rhs.abs());
    }

    // Exact Landen identity: Li_2(x) + Li_2(x / (x - 1)) = -0.5 * ln(1 - x)^2.
    for &x in &[-100.0_f64, -3.5, -0.7, -0.1, 0.25, 0.75] {
        let lhs = dilog(x) + dilog(x / (x - 1.0));
        let ln1mx = (1.0 - x).ln();
        let rhs = -0.5 * ln1mx * ln1mx;

        assert!((lhs - rhs).abs() <= 5.0e-15 * rhs.abs().max(1.0));
    }

    // Exact duplication identity: Li_2(x) + Li_2(-x) = 0.5 * Li_2(x^2) for |x| <= 1.
    for &x in &[0.1_f64, 0.4, 0.75, 0.95, 1.0] {
        let lhs = dilog(x) + dilog(-x);
        let rhs = 0.5 * dilog(x * x);

        assert!((lhs - rhs).abs() <= 2.0e-15 * rhs.abs().max(1.0));
    }

    assert_eq!(alloc_count() - before, 0, "dilog must allocate 0 times");
    println!("dilog 21-pt audit [-1e6, 1]: max_ulp={max_ulp} (max_rel={max_rel:.3e})");

    // Edge cases & f32 wrapper.
    assert!(dilog(f64::NAN).is_nan());
    assert!(dilog(1.000_000_1_f64).is_nan());
    assert!(dilog(f64::INFINITY).is_nan());
    assert_eq!(dilog(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert!(dilog(-0.0_f64).is_sign_negative() && dilog(-0.0_f64) == 0.0);
    assert!((dilog(0.5_f32) - 0.582_240_5_f32).abs() < 1.0e-6);
}

#[test]
fn debye_reference_identities_asymptotics_edges_and_zero_allocs() {
    let mut max_ulp1 = 0_u64;
    let mut max_ulp3 = 0_u64;
    let mut max_rel1 = 0.0_f64;
    let mut max_rel3 = 0.0_f64;
    let before = alloc_count();

    for &(x, ref_d1, ref_d3) in &DEBYE_REFS {
        let got_d1 = debye_1(x);
        let got_d3 = debye_3(x);

        let ulp1 = ulp_diff_f64(got_d1, ref_d1);
        let ulp3 = ulp_diff_f64(got_d3, ref_d3);
        let rel1 = (got_d1 - ref_d1).abs() / ref_d1.abs();
        let rel3 = (got_d3 - ref_d3).abs() / ref_d3.abs();

        max_ulp1 = max_ulp1.max(ulp1);
        max_ulp3 = max_ulp3.max(ulp3);
        max_rel1 = max_rel1.max(rel1);
        max_rel3 = max_rel3.max(rel3);

        assert!(
            rel1 < 1.0e-14 && ulp1 <= 2,
            "debye_1({x:e}): got={got_d1:e} ref={ref_d1:e} rel={rel1:e} ulp={ulp1}"
        );
        assert!(
            rel3 < 1.0e-14 && ulp3 <= 2,
            "debye_3({x:e}): got={got_d3:e} ref={ref_d3:e} rel={rel3:e} ulp={ulp3}"
        );
    }

    // Exact closed-form identity connecting D_1 and Li_2:
    // x * D_1(x) = pi^2 / 6 + x * ln(1 - e^{-x}) - Li_2(e^{-x})
    let pi2_6 = core::f64::consts::PI * core::f64::consts::PI / 6.0;

    for &x in &[0.25_f64, 1.0, 2.0, 4.5, 12.0, 40.0] {
        let ex = (-x).exp();
        let lhs = x * debye_1(x);
        let rhs = pi2_6 + x * (-ex).ln_1p() - dilog(ex);

        assert!((lhs - rhs).abs() <= 4.0e-15 * rhs.abs());
    }

    // Large-x asymptotics (including x = 1e100 where naive x^3 would overflow!).
    let pi2 = core::f64::consts::PI * core::f64::consts::PI;
    let pi4 = pi2 * pi2;

    for &x in &[200.0_f64, 1.0e6, 1.0e50, 1.0e100] {
        let d1_asym = (pi2 / 6.0) / x;
        let d3_asym = (((pi4 / 5.0) / x) / x) / x;

        assert!(ulp_diff_f64(debye_1(x), d1_asym) <= 1);
        assert!(ulp_diff_f64(debye_3(x), d3_asym) <= 2);
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "debye_1/debye_3 must allocate 0 times"
    );
    println!(
        "Debye 19-pt audit [0, 1e6]: D_1 max_ulp={max_ulp1} ({max_rel1:.3e}), D_3 max_ulp={max_ulp3} ({max_rel3:.3e})"
    );

    // Edge cases & f32 wrappers.
    assert_eq!(debye_1(0.0_f64), 1.0);
    assert_eq!(debye_3(0.0_f64), 1.0);
    assert_eq!(debye_1(f64::INFINITY), 0.0);
    assert_eq!(debye_3(f64::INFINITY), 0.0);
    assert!(debye_1(-1.0_f64).is_nan());
    assert!(debye_3(-1.0_f64).is_nan());
    assert!(debye_1(f64::NAN).is_nan());
    assert!(debye_3(f64::NAN).is_nan());
    assert!((debye_1(1.0_f32) - 0.777_504_6_f32).abs() < 1.0e-6);
    assert!((debye_3(1.0_f32) - 0.674_415_6_f32).abs() < 1.0e-6);
}
