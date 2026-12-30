//! Comprehensive verification for BS28: AlignedBuf, padded-LD MatrixLayout,
//! disjoint mutable partitioners, fast-path copy_from, BatchedMatrixView,
//! rank-N TensorView, AoSoAView, and zero-alloc warm-loop guarantees.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use broomstick_views::*;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to System while counting allocations in TLS.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: forwarded preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: forwarded preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: forwarded preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: forwarded preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));

    let res = f();

    TRACKING.with(|t| t.set(false));
    let count = ALLOCS.with(Cell::get);

    (res, count)
}

#[test]
fn aligned_buf_enforces_cache_line_and_uma_page_alignments() {
    let b64: CacheLine64Buf<f64> = AlignedBuf::try_zeroed(137).unwrap();
    let b128: CacheLine128Buf<f64> = AlignedBuf::try_zeroed(137).unwrap();
    let b4k: Page4KBuf<f64> = AlignedBuf::try_zeroed(513).unwrap();
    let b16k: Page16KBuf<f64> = AlignedBuf::try_zeroed(2049).unwrap();

    assert_eq!(b64.as_ptr() as usize % CACHE_LINE_64, 0);
    assert_eq!(b128.as_ptr() as usize % CACHE_LINE_128, 0);
    assert_eq!(b4k.as_ptr() as usize % PAGE_4K, 0);
    assert_eq!(b16k.as_ptr() as usize % PAGE_16K, 0);
    assert!(b64.is_aligned() && b128.is_aligned() && b4k.is_aligned() && b16k.is_aligned());
    assert!(b64.iter().all(|&x| x == 0.0));
    assert!(b16k.iter().all(|&x| x == 0.0));

    // Empty buffers also uphold alignment without allocating.
    let (empty, allocs) = count_allocs(AlignedBuf::<f64, PAGE_16K>::new);

    assert_eq!(allocs, 0);
    assert!(empty.is_empty());
    assert_eq!(empty.as_ptr() as usize % PAGE_16K, 0);

    // Invalid alignments are rejected cleanly without panicking.
    assert!(matches!(
        AlignedBuf::<f64, 3>::try_with_capacity(16),
        Err(AlignedAllocError::InvalidAlignment {
            align: 3,
            min_align: 8
        })
    ));
    assert!(matches!(
        AlignedBuf::<f64, 4>::try_with_capacity(16),
        Err(AlignedAllocError::InvalidAlignment {
            align: 4,
            min_align: 8
        })
    ));
    assert!(matches!(
        AlignedBuf::<f64, 0>::try_with_capacity(16),
        Err(AlignedAllocError::InvalidAlignment {
            align: 0,
            min_align: 8
        })
    ));
}

#[test]
fn aligned_buf_drop_and_zst_and_clone_semantics() {
    static DROPS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Tracked(usize);

    impl Drop for Tracked {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    DROPS.store(0, Ordering::SeqCst);

    {
        let mut buf: AlignedBuf<Tracked, 64> = AlignedBuf::try_with_capacity(4).unwrap();

        for i in 0..10 {
            buf.try_push(Tracked(i)).unwrap();
        }

        assert_eq!(buf.as_ptr() as usize % 64, 0);
        assert_eq!(buf.len(), 10);

        let cloned = buf.clone();
        assert_eq!(cloned, buf);
        assert_eq!(cloned.as_ptr() as usize % 64, 0);

        buf.truncate(4);
        assert_eq!(DROPS.load(Ordering::SeqCst), 6);

        buf.clear();
        assert_eq!(DROPS.load(Ordering::SeqCst), 10);
    }

    // Cloned buffer's 10 elements also dropped.
    assert_eq!(DROPS.load(Ordering::SeqCst), 20);

    // Zero-sized types work with zero allocations.
    let (mut zst, allocs) = count_allocs(|| {
        let mut b = AlignedBuf::<(), 128>::try_with_capacity(100).unwrap();
        b.try_resize(100, ()).unwrap();
        b
    });

    assert_eq!(allocs, 0);
    assert_eq!(zst.len(), 100);
    assert_eq!(zst.as_ptr() as usize % 128, 0);
    zst.clear();
    assert!(zst.is_empty());
}

#[test]
fn padded_ld_aligned_matrix_layout_aligns_every_row_and_col() {
    let row_layout = MatrixLayout::row_major_byte_aligned::<f64>(11, 13, CACHE_LINE_128).unwrap();

    // 128 B / 8 B = 16 f64 elements -> cols=13 rounds up to ld=16.
    assert_eq!(row_layout.row_major_leading_dimension(), Some(16));
    assert_eq!(row_layout.buffer_len(), 11 * 16);

    let buf: CacheLine128Buf<f64> = AlignedBuf::try_zeroed(row_layout.buffer_len()).unwrap();
    let mut storage = buf.into_matrix_storage(row_layout).unwrap();

    for r in 0..11 {
        let row_ptr = storage.view().row(r).unwrap().as_ptr() as usize;
        assert_eq!(row_ptr % CACHE_LINE_128, 0, "row {r} must be 128B aligned");
    }

    storage.view_mut()[(10, 12)] = 42.5;
    assert_eq!(storage[(10, 12)], 42.5);

    let col_layout = MatrixLayout::col_major_byte_aligned::<f32>(9, 7, CACHE_LINE_64).unwrap();

    // 64 B / 4 B = 16 f32 elements -> rows=9 rounds up to ld=16.
    assert_eq!(col_layout.col_major_leading_dimension(), Some(16));
    assert_eq!(col_layout.buffer_len(), 7 * 16);

    let cbuf: CacheLine64Buf<f32> = AlignedBuf::try_zeroed(col_layout.buffer_len()).unwrap();
    let cstorage = cbuf.into_matrix_storage(col_layout).unwrap();

    for c in 0..7 {
        let col_ptr = cstorage.view().column(c).unwrap().as_ptr() as usize;
        assert_eq!(col_ptr % CACHE_LINE_64, 0, "col {c} must be 64B aligned");
    }

    // Direct element-aligned constructors.
    assert_eq!(
        MatrixLayout::row_major_aligned(5, 9, 8)
            .unwrap()
            .row_major_leading_dimension(),
        Some(16)
    );
    assert_eq!(
        MatrixLayout::col_major_aligned(9, 5, 8)
            .unwrap()
            .col_major_leading_dimension(),
        Some(16)
    );
    assert!(MatrixLayout::row_major_aligned(5, 9, 0).is_err());
    assert!(MatrixLayout::col_major_aligned(5, 9, 0).is_err());
}

#[test]
fn disjoint_row_chunks_col_chunks_and_tiles_mut_have_zero_aliasing() {
    let mut data: Vec<usize> = vec![0; 7 * 11];

    // Hold ALL mutable tiles simultaneously and write distinct values into every cell.
    let view = MatrixViewMut::from_row_major(&mut data, 7, 11).unwrap();
    let mut tiles: Vec<MatrixViewMut<'_, usize>> = view.into_tiles_mut(3, 4).unwrap().collect();

    // ceil(7/3) * ceil(11/4) = 3 * 3 = 9 tiles.
    assert_eq!(tiles.len(), 9);
    assert_eq!(tiles[0].shape(), (3, 4));
    assert_eq!(tiles[2].shape(), (3, 3));
    assert_eq!(tiles[6].shape(), (1, 4));
    assert_eq!(tiles[8].shape(), (1, 3));

    for (tile_id, tile) in tiles.iter_mut().enumerate() {
        for cell in tile.iter_mut() {
            assert_eq!(*cell, 0, "cell visited twice across tiles!");
            *cell = tile_id + 1;
        }
    }

    drop(tiles);

    assert!(data.iter().all(|&v| v > 0));
    assert_eq!(data[0], 1);
    assert_eq!(data[7 * 11 - 1], 9);

    // Double-ended iteration over tiles & row chunks on reversed strided matrix.
    let mut rev_data: Vec<i32> = (0..20).collect();
    let rev = MatrixViewMut::from_row_major(&mut rev_data, 4, 5)
        .unwrap()
        .into_reverse_rows()
        .into_reverse_cols();

    let mut row_iter = rev.into_row_chunks_mut(2).unwrap();
    assert_eq!(row_iter.len(), 2);

    let mut back = row_iter.next_back().unwrap();
    let mut front = row_iter.next().unwrap();
    assert_eq!(row_iter.len(), 0);

    front[(0, 0)] = -1;
    back[(1, 4)] = -2;
    drop(front);
    drop(back);

    assert_eq!(rev_data[19], -1);
    assert_eq!(rev_data[0], -2);

    // Edge cases: zero chunk size rejected; empty matrix yields zero tiles.
    let mut empty: [i32; 0] = [];
    let em = MatrixViewMut::from_row_major(&mut empty, 0, 5).unwrap();
    assert_eq!(em.into_tiles_mut(2, 2).unwrap().len(), 0);

    let mut buf = [0; 4];
    let m = MatrixViewMut::from_row_major(&mut buf, 2, 2).unwrap();
    assert!(m.into_row_chunks_mut(0).is_err());
}

#[test]
fn matrix_copy_from_fast_paths_match_exact_semantics() {
    let nrows = 23;
    let ncols = 31;

    // 1. Contiguous row-major -> row-major.
    let src_row: Vec<f64> = (0..nrows * ncols)
        .map(|i| (i as f64) * 1.25 - 7.0)
        .collect();
    let mut dst_row = vec![0.0_f64; nrows * ncols];

    MatrixViewMut::from_row_major(&mut dst_row, nrows, ncols)
        .unwrap()
        .copy_from(MatrixView::from_row_major(&src_row, nrows, ncols).unwrap())
        .unwrap();

    assert_eq!(dst_row, src_row);

    // 2. Contiguous col-major -> col-major.
    let mut dst_col = vec![0.0_f64; nrows * ncols];

    MatrixViewMut::from_col_major(&mut dst_col, nrows, ncols)
        .unwrap()
        .copy_from(MatrixView::from_col_major(&src_row, nrows, ncols).unwrap())
        .unwrap();

    assert_eq!(dst_col, src_row);

    // 3. Padded row-major -> padded row-major (different leading dimensions).
    let ld_src = 40;
    let ld_dst = 48;
    let mut padded_src = vec![-1.0_f64; nrows * ld_src];
    let mut padded_dst = vec![-2.0_f64; nrows * ld_dst];

    for r in 0..nrows {
        for c in 0..ncols {
            padded_src[r * ld_src + c] = (r * 100 + c) as f64;
        }
    }

    let l_src = MatrixLayout::row_major(nrows, ncols, ld_src).unwrap();
    let l_dst = MatrixLayout::row_major(nrows, ncols, ld_dst).unwrap();

    l_dst
        .view_mut(&mut padded_dst)
        .unwrap()
        .copy_from(l_src.view(&padded_src).unwrap())
        .unwrap();

    let v_dst = l_dst.view(&padded_dst).unwrap();
    for r in 0..nrows {
        for c in 0..ncols {
            assert_eq!(v_dst[(r, c)], (r * 100 + c) as f64);
        }
        // Padding stays untouched.
        assert_eq!(padded_dst[r * ld_dst + ncols], -2.0);
    }

    // 4. Padded col-major -> padded col-major.
    let l_csrc = MatrixLayout::col_major(nrows, ncols, 32).unwrap();
    let l_cdst = MatrixLayout::col_major(nrows, ncols, 36).unwrap();
    let mut csrc = vec![0.0_f64; l_csrc.buffer_len()];
    let mut cdst = vec![-9.0_f64; l_cdst.buffer_len()];

    {
        let mut mv = l_csrc.view_mut(&mut csrc).unwrap();
        for r in 0..nrows {
            for c in 0..ncols {
                mv[(r, c)] = (r * 1000 + c) as f64;
            }
        }
    }

    l_cdst
        .view_mut(&mut cdst)
        .unwrap()
        .copy_from(l_csrc.view(&csrc).unwrap())
        .unwrap();

    let cv = l_cdst.view(&cdst).unwrap();
    for r in 0..nrows {
        for c in 0..ncols {
            assert_eq!(cv[(r, c)], (r * 1000 + c) as f64);
        }
    }

    // 5. Orthogonal layout (row-major <- col-major blocked transpose copy).
    let mut trans_dst = vec![0.0_f64; nrows * ncols];

    MatrixViewMut::from_row_major(&mut trans_dst, nrows, ncols)
        .unwrap()
        .copy_from(l_csrc.view(&csrc).unwrap())
        .unwrap();

    let tv = MatrixView::from_row_major(&trans_dst, nrows, ncols).unwrap();
    for r in 0..nrows {
        for c in 0..ncols {
            assert_eq!(tv[(r, c)], (r * 1000 + c) as f64);
        }
    }

    // 6. General strided + reversed copy.
    let mut rev_dst = vec![0.0_f64; nrows * ncols];
    MatrixViewMut::from_row_major(&mut rev_dst, nrows, ncols)
        .unwrap()
        .into_reverse_rows()
        .into_reverse_cols()
        .copy_from(tv)
        .unwrap();

    let rv = MatrixView::from_row_major(&rev_dst, nrows, ncols)
        .unwrap()
        .reverse_rows()
        .reverse_cols();
    for r in 0..nrows {
        for c in 0..ncols {
            assert_eq!(rv[(r, c)], (r * 1000 + c) as f64);
        }
    }
}

#[test]
fn batched_matrix_and_tensor_views_validate_indexing_slicing_and_injectivity() {
    let mut data: Vec<i32> = (0..4 * 3 * 5).collect();

    let batch = BatchedMatrixViewMut::from_contiguous(&mut data, 4, 3, 5).unwrap();
    assert_eq!(batch.shape(), (4, 3, 5));
    assert!(batch.is_contiguous());

    // Disjoint concurrent mutation across all matrices in the batch.
    let mut mats: Vec<MatrixViewMut<'_, i32>> = batch.into_matrices().collect();
    assert_eq!(mats.len(), 4);

    for (b, mat) in mats.iter_mut().enumerate() {
        mat[(0, 0)] = (b as i32 + 1) * 1000;
    }

    drop(mats);

    let bview = BatchedMatrixView::from_contiguous(&data, 4, 3, 5).unwrap();
    assert_eq!(bview[(0, 0, 0)], 1000);
    assert_eq!(bview[(1, 0, 0)], 2000);
    assert_eq!(bview[(2, 0, 0)], 3000);
    assert_eq!(bview[(3, 0, 0)], 4000);

    // Reject overlapping batch stride for mutable view.
    assert_eq!(
        BatchedMatrixViewMut::from_strided(&mut data, 4, 4, Layout::try_row_major(3, 5).unwrap())
            .unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );

    // Rank-4 TensorView slicing, permutation, axis reversal, and contiguous checks.
    let mut tdata: Vec<i32> = (0..2 * 3 * 4 * 5).collect();
    let tv = TensorView::from_contiguous(&tdata, [2, 3, 4, 5]).unwrap();

    assert!(tv.is_contiguous());
    assert_eq!(tv[[1, 2, 3, 4]], 119);

    let perm = tv.permute([3, 1, 0, 2]).unwrap();
    assert!(!perm.is_contiguous());
    assert_eq!(perm.shape(), [5, 3, 2, 4]);
    assert_eq!(perm[[4, 2, 1, 3]], 119);

    let sliced = tv.slice([0..2, 1..3, 1..4, 2..5]).unwrap();
    assert_eq!(sliced.shape(), [2, 2, 3, 3]);
    assert_eq!(sliced[[1, 1, 2, 2]], 119);

    let rev = tv.reverse_axis(3).unwrap();
    assert_eq!(rev[[1, 2, 3, 0]], 119);

    // Disjoint split on rank-4 mutable tensor.
    let tmut = TensorViewMut::from_contiguous(&mut tdata, [2, 3, 4, 5]).unwrap();
    let (mut left, mut right) = tmut.split_axis(0, 1).unwrap();
    left[[0, 0, 0, 0]] = -11;
    right[[0, 2, 3, 4]] = -22;
    drop(left);
    drop(right);

    assert_eq!(tdata[0], -11);
    assert_eq!(tdata[119], -22);

    // Aliasing rank-3 strides rejected for TensorViewMut.
    let mut small = [0i32; 32];
    assert_eq!(
        TensorViewMut::from_strided(&mut small, [2, 2, 2], [2, 2, 1]).unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );
}

#[test]
fn aosoa_zero_gather_pack_unpack_and_disjoint_blocks() {
    const LANES: usize = 4;
    let items = 11;
    let fields = 3;

    let layout = AoSoALayout::<LANES>::aligned(items, fields, 16).unwrap();

    // 3 * 4 = 12 -> padded to 16 elements per block.
    assert_eq!(layout.num_blocks(), 3);
    assert_eq!(layout.tail_lanes(), 3);
    assert_eq!(layout.block_stride(), 16);
    assert_eq!(layout.buffer_len(), 48);

    let mut raw: CacheLine64Buf<f64> = AlignedBuf::try_zeroed(layout.buffer_len()).unwrap();
    let src_data: Vec<f64> = (0..items * fields).map(|i| (i as f64) + 0.5).collect();
    let src_mat = MatrixView::from_row_major(&src_data, items, fields).unwrap();

    {
        let mut aosoa = AoSoAViewMut::from_layout(&mut raw, layout).unwrap();
        aosoa.pack_from_matrix(src_mat).unwrap();

        // Direct zero-gather contiguous SIMD lane access.
        let b0_f1: &[f64; LANES] = aosoa.block_field(0, 1).unwrap();
        assert_eq!(*b0_f1, [1.5, 4.5, 7.5, 10.5]);

        // Disjoint concurrent mutation across all micro-panel blocks.
        let mut blocks: Vec<MatrixViewMut<'_, f64>> = aosoa.into_blocks_mut().collect();
        assert_eq!(blocks.len(), 3);

        for block in &mut blocks {
            for v in block.iter_mut() {
                *v *= 2.0;
            }
        }
    }

    let mut unpacked = vec![0.0_f64; items * fields];
    let mut dst_mat = MatrixViewMut::from_row_major(&mut unpacked, items, fields).unwrap();

    AoSoAView::from_layout(&raw, layout)
        .unwrap()
        .unpack_to_matrix(&mut dst_mat)
        .unwrap();

    for (u, s) in unpacked.iter().zip(src_data.iter()) {
        assert_eq!(*u, s * 2.0);
    }
}

#[test]
fn warm_loop_views_and_aligned_buf_reuse_perform_zero_allocations() {
    let mut buf_a: CacheLine128Buf<f64> = AlignedBuf::try_zeroed(64 * 64).unwrap();
    let mut buf_b: CacheLine128Buf<f64> = AlignedBuf::try_zeroed(64 * 64).unwrap();
    let mut buf_scratch: CacheLine64Buf<f64> = AlignedBuf::try_with_capacity(64 * 64).unwrap();

    for (i, v) in buf_a.iter_mut().enumerate() {
        *v = i as f64;
    }

    let aosoa_layout = AoSoALayout::<8>::aligned(64, 4, 32).unwrap();
    let mut aosoa_buf: CacheLine64Buf<f64> =
        AlignedBuf::try_zeroed(aosoa_layout.buffer_len()).unwrap();
    let mut aos_mat_buf: CacheLine64Buf<f64> = AlignedBuf::try_zeroed(64 * 4).unwrap();

    let (_, allocs) = count_allocs(|| {
        for _ in 0..32 {
            buf_scratch.clear();
            buf_scratch.try_copy_from_slice(&buf_a).unwrap();

            let src = MatrixView::from_row_major(&buf_scratch, 64, 64).unwrap();
            let mut dst = MatrixViewMut::from_row_major(&mut buf_b, 64, 64).unwrap();
            dst.copy_from(src).unwrap();

            for mut tile in dst.into_tiles_mut(16, 16).unwrap() {
                for v in tile.iter_mut() {
                    *v += 1.0;
                }
            }

            let batch = BatchedMatrixViewMut::from_contiguous(&mut buf_b, 4, 32, 32).unwrap();
            for mut m in batch.into_matrices() {
                m[(0, 0)] *= 0.5;
            }

            let src4 = MatrixView::from_row_major(&buf_a[..256], 64, 4).unwrap();
            let mut aosoa = AoSoAViewMut::from_layout(&mut aosoa_buf, aosoa_layout).unwrap();
            aosoa.pack_from_matrix(src4).unwrap();

            let mut dst4 = MatrixViewMut::from_row_major(&mut aos_mat_buf, 64, 4).unwrap();
            aosoa.unpack_to_matrix(&mut dst4).unwrap();
        }
    });

    assert_eq!(allocs, 0, "warm-loop view operations must not allocate");
}
