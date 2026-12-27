//! Shared constants and 4-way ZMM ILP helper macros for `x86_64` AVX-512 `elem` backends.

pub(super) const EXP_LIMIT_F64: f64 = 708.0;
pub(super) const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
pub(super) const LN2_LO_F64: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
pub(super) const LOG2_E_F64: f64 = core::f64::consts::LOG2_E;
pub(super) const PIO2_1_F64: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
pub(super) const PIO2_2_F64: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
pub(super) const PIO2_3_F64: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
pub(super) const FRAC_2_PI_F64: f64 = core::f64::consts::FRAC_2_PI;
pub(super) const TRIG_LIMIT_F64: f64 = 524_288.0;

pub(super) const EXP_LIMIT_F32: f32 = 87.0;
pub(super) const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200);
pub(super) const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e);
pub(super) const LN2_LO2_F32: f32 = f32::from_bits(0x2977_9abd);
pub(super) const LOG2_E_F32: f32 = core::f32::consts::LOG2_E;
pub(super) const PIO2_1_F32: f32 = f32::from_bits(0x3fc9_0800);
pub(super) const PIO2_2_F32: f32 = f32::from_bits(0x397b_5000);
pub(super) const PIO2_3_F32: f32 = f32::from_bits(0x3288_85a3);
pub(super) const FRAC_2_PI_F32: f32 = core::f32::consts::FRAC_2_PI;
pub(super) const TRIG_LIMIT_F32: f32 = 2_048.0;

macro_rules! map4 {
    ($a:expr, $m:ident) => {
        [$a[0].$m(), $a[1].$m(), $a[2].$m(), $a[3].$m()]
    };
}

macro_rules! bin4 {
    ($a:expr, $m:ident, $b:expr) => {
        [
            $a[0].$m($b[0]),
            $a[1].$m($b[1]),
            $a[2].$m($b[2]),
            $a[3].$m($b[3]),
        ]
    };
}

macro_rules! bin4s {
    ($a:expr, $m:ident, $s:expr) => {{
        let s = $s;
        [$a[0].$m(s), $a[1].$m(s), $a[2].$m(s), $a[3].$m(s)]
    }};
}

macro_rules! fma4 {
    ($a:expr, $b:expr, $c:expr) => {
        [
            $a[0].fmadd($b[0], $c[0]),
            $a[1].fmadd($b[1], $c[1]),
            $a[2].fmadd($b[2], $c[2]),
            $a[3].fmadd($b[3], $c[3]),
        ]
    };
}

macro_rules! fma4ss {
    ($a:expr, $b:expr, $c:expr) => {{
        let b = $b;
        let c = $c;
        [
            $a[0].fmadd(b, c),
            $a[1].fmadd(b, c),
            $a[2].fmadd(b, c),
            $a[3].fmadd(b, c),
        ]
    }};
}

macro_rules! fma4sc {
    ($a:expr, $b:expr, $c:expr) => {{
        let b = $b;
        [
            $a[0].fmadd(b, $c[0]),
            $a[1].fmadd(b, $c[1]),
            $a[2].fmadd(b, $c[2]),
            $a[3].fmadd(b, $c[3]),
        ]
    }};
}

macro_rules! sel4 {
    ($ty:ty, $m:expr, $t:expr, $f:expr) => {
        [
            <$ty>::select($m[0], $t[0], $f[0]),
            <$ty>::select($m[1], $t[1], $f[1]),
            <$ty>::select($m[2], $t[2], $f[2]),
            <$ty>::select($m[3], $t[3], $f[3]),
        ]
    };
}

macro_rules! sel4ts {
    ($ty:ty, $m:expr, $t:expr, $f:expr) => {{
        let t = $t;
        [
            <$ty>::select($m[0], t, $f[0]),
            <$ty>::select($m[1], t, $f[1]),
            <$ty>::select($m[2], t, $f[2]),
            <$ty>::select($m[3], t, $f[3]),
        ]
    }};
}

macro_rules! sel4fs {
    ($ty:ty, $m:expr, $t:expr, $f:expr) => {{
        let f = $f;
        [
            <$ty>::select($m[0], $t[0], f),
            <$ty>::select($m[1], $t[1], f),
            <$ty>::select($m[2], $t[2], f),
            <$ty>::select($m[3], $t[3], f),
        ]
    }};
}
