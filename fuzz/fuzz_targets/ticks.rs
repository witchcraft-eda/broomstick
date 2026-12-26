#![no_main]

use broomstick::core::ticks::{
    LogMinorStyle, TickConfig, extended_wilkinson_ticks, log_decade_ticks, si_engineering_ticks,
    symlog_ticks,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 26 {
        return;
    }

    let a = f64::from_le_bytes(data[0..8].try_into().unwrap());
    let b = f64::from_le_bytes(data[8..16].try_into().unwrap());
    let linthresh = f64::from_le_bytes(data[16..24].try_into().unwrap());
    let target = (data[24] as usize % 16).max(1);
    let loose = (data[25] & 1) != 0;
    let minor_style = match (data[25] >> 1) % 3 {
        0 => LogMinorStyle::None,
        1 => LogMinorStyle::TwoThreeFive,
        _ => LogMinorStyle::FullDecade,
    };

    let (dmin, dmax) = if a.is_finite() && b.is_finite() && a > b {
        (b, a)
    } else {
        (a, b)
    };

    let cfg = TickConfig::default()
        .with_target_count(target)
        .with_loose(loose);

    if let Ok(layout) = extended_wilkinson_ticks(dmin, dmax, cfg) {
        assert!(!layout.major.is_empty());
        assert!(layout.major.iter().all(|v| v.is_finite()));
        assert!(layout.major.windows(2).all(|w| w[0] < w[1]));
    }

    if let Ok(si) = si_engineering_ticks(dmin, dmax, cfg) {
        assert_eq!(si.scaled_major.len(), si.layout.major.len());
        assert!(si.scaled_major.iter().all(|v| v.is_finite()));
    }

    if let Ok(log_t) = log_decade_ticks(dmin, dmax, target, minor_style) {
        assert!(!log_t.major.is_empty());
        assert!(log_t.major.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(log_t.major.windows(2).all(|w| w[0] < w[1]));
    }

    if let Ok(sym) = symlog_ticks(dmin, dmax, linthresh, target, minor_style) {
        assert!(!sym.major.is_empty());
        assert!(sym.major.iter().all(|v| v.is_finite()));
        assert!(sym.major.windows(2).all(|w| w[0] < w[1]));
    }
});
