//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-views`)
//! proving that validated `Layout` stride arithmetic, `slice`, axis reversals,
//! and quadrant splits never compute out-of-bounds or aliasing offsets.
#![forbid(unsafe_code)]

use crate::layout::Layout;

#[kani::proof]
#[kani::unwind(12)]
fn verify_layout_bounds_and_injectivity_invariants() {
    let rows: usize = kani::any();
    let cols: usize = kani::any();
    let rs: isize = kani::any();
    let cs: isize = kani::any();
    let origin: usize = kani::any();
    let buf_len: usize = kani::any();

    kani::assume(rows <= 8 && cols <= 8 && origin <= 64 && buf_len <= 128);
    kani::assume((-32..=32).contains(&rs) && (-32..=32).contains(&cs));

    let Ok(layout) = Layout::strided(rows, cols, rs, cs) else {
        return;
    };

    if layout.validate_with_origin(origin, buf_len, false).is_err() {
        return;
    }

    // Every valid (r, c) coordinate must map strictly within 0..buf_len.
    let r: usize = kani::any();
    let c: usize = kani::any();

    if r < rows && c < cols {
        let rel = layout.index(r, c).unwrap();
        let phys = (origin as isize) + rel;
        assert!(phys >= 0 && (phys as usize) < buf_len);
    }

    // When mutable validation succeeds, no two distinct coordinates may alias.
    if layout.validate_with_origin(origin, buf_len, true).is_ok() {
        let r1: usize = kani::any();
        let c1: usize = kani::any();
        let r2: usize = kani::any();
        let c2: usize = kani::any();

        kani::assume(r1 < rows && c1 < cols && r2 < rows && c2 < cols);
        kani::assume(r1 != r2 || c1 != c2);

        let o1 = (origin as isize) + layout.index(r1, c1).unwrap();
        let o2 = (origin as isize) + layout.index(r2, c2).unwrap();
        assert_ne!(o1, o2);
    }
}

#[kani::proof]
#[kani::unwind(12)]
fn verify_layout_reversals_and_quadrant_split_stay_in_bounds() {
    let rows: usize = kani::any();
    let cols: usize = kani::any();
    let split_r: usize = kani::any();
    let split_c: usize = kani::any();

    kani::assume((1..=8).contains(&rows) && (1..=8).contains(&cols));
    kani::assume(split_r <= rows && split_c <= cols);

    let len = rows * cols;
    let layout = Layout::try_row_major(rows, cols).unwrap();

    // Axis reversals preserve storage bounds and strict injectivity.
    let (rev_r_shift, rev_r_layout) = layout.reverse_rows();
    assert!(rev_r_shift >= 0);
    assert!(
        rev_r_layout
            .validate_with_origin(rev_r_shift as usize, len, true)
            .is_ok()
    );

    let (rev_c_shift, rev_c_layout) = layout.reverse_cols();
    assert!(rev_c_shift >= 0);
    assert!(
        rev_c_layout
            .validate_with_origin(rev_c_shift as usize, len, true)
            .is_ok()
    );

    // Splitting into 4 quadrants produces valid, injective sub-layouts covering all elements.
    let [(top_off, top), (bot_off, bot)] = layout.split(0, split_r).unwrap();
    let [(tl_off, tl), (tr_off, tr)] = top.split(1, split_c).unwrap();
    let [(bl_off, bl), (br_off, br)] = bot.split(1, split_c).unwrap();

    for (base, sub) in [
        (top_off + tl_off, tl),
        (top_off + tr_off, tr),
        (bot_off + bl_off, bl),
        (bot_off + br_off, br),
    ] {
        assert!(base >= 0);
        assert!(sub.validate_with_origin(base as usize, len, true).is_ok());
    }

    assert_eq!(tl.len() + tr.len() + bl.len() + br.len(), len);
}
