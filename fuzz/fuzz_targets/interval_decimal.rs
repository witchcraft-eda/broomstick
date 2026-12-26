#![no_main]

use broomstick::Interval;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 256 {
        return;
    }

    let split = (data[0] as usize) % data.len();
    let Ok(lo_str) = core::str::from_utf8(&data[..split]) else {
        return;
    };
    let Ok(hi_str) = core::str::from_utf8(&data[split..]) else {
        return;
    };

    if let Ok(iv) = Interval::<f64>::parse_bounds(lo_str, hi_str) {
        if let Some((d_lo, d_hi)) = iv.decimal_bounds(6) {
            if let Ok(roundtrip) = Interval::<f64>::parse_bounds(&d_lo, &d_hi) {
                assert!(iv.is_subset_of(roundtrip));
            }
        }
    }

    if let Ok(iv32) = Interval::<f32>::parse_bounds(lo_str, hi_str) {
        if let Some((d_lo, d_hi)) = iv32.decimal_bounds(4) {
            if let Ok(roundtrip) = Interval::<f32>::parse_bounds(&d_lo, &d_hi) {
                assert!(iv32.is_subset_of(roundtrip));
            }
        }
    }
});
