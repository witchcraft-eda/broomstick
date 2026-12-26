//! Integration tests for strided `VectorView` and `MatrixView` slicing and quadrants.

use broomstick_views::*;

#[test]
fn signed_strides_are_measured_in_elements() {
    let layout = Layout::strided(4, 5, 10, 2).unwrap();

    assert_eq!(layout.row_stride(), 10);
    assert_eq!(layout.col_stride(), 2);
}

#[test]
fn reverse_rows_cols_and_negative_stride_views() {
    let mut data: Vec<i32> = (0..12).collect();

    // 3x4 row-major:
    // [0, 1,  2,  3]
    // [4, 5,  6,  7]
    // [8, 9, 10, 11]
    let view = MatrixView::from_row_major(&data, 3, 4).unwrap();
    let rev_r = view.reverse_rows();

    assert_eq!(rev_r.strides(), (-4, 1));
    assert!(!rev_r.layout().is_non_negative_strides());
    assert_eq!(rev_r[(0, 0)], 8);
    assert_eq!(rev_r[(2, 3)], 3);
    assert!(rev_r.as_row_major_slice().is_none());

    let rev_rc = rev_r.reverse_cols();

    assert_eq!(rev_rc.strides(), (-4, -1));
    assert_eq!(rev_rc[(0, 0)], 11);
    assert_eq!(rev_rc[(2, 3)], 0);

    let collected: Vec<i32> = rev_rc.iter().copied().collect();
    let expected: Vec<i32> = (0..12).rev().collect();

    assert_eq!(collected, expected);

    // Mutating through reversed and split views touches exact cells without aliasing.
    let mut mut_view = MatrixViewMut::from_row_major(&mut data, 3, 4)
        .unwrap()
        .into_reverse_rows()
        .into_reverse_cols();
    {
        let (mut top, mut bot) = mut_view.reborrow().split_at_rows(1).unwrap();
        top[(0, 0)] = 999; // original (2, 3) -> index 11
        bot[(1, 3)] = 888; // original (0, 0) -> index 0
    }

    assert_eq!(data[11], 999);
    assert_eq!(data[0], 888);

    // Construct directly with negative strides and explicit origin:
    let direct =
        MatrixView::from_strided_with_origin(&data, 11, Layout::strided(3, 4, -4, -1).unwrap())
            .unwrap();

    assert_eq!(direct[(0, 0)], 999);
    assert_eq!(direct[(2, 3)], 888);

    // Out-of-bounds negative origin rejected:
    assert!(
        MatrixView::from_strided_with_origin(&data, 10, Layout::strided(3, 4, -4, -1).unwrap())
            .is_err()
    );

    // Overlapping negative strides rejected for mutable view:
    assert_eq!(
        MatrixViewMut::from_strided_with_origin(
            &mut data,
            6,
            Layout::strided(2, 3, 2, -1).unwrap(),
        )
        .unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );
}

#[test]
fn vector_reverse_and_negative_stride() {
    let mut data = [10, 20, 30, 40, 50];
    let v = VectorView::from_slice(&data).reverse();

    assert_eq!(v.stride(), -1);
    assert_eq!(
        v.iter().copied().collect::<Vec<_>>(),
        vec![50, 40, 30, 20, 10]
    );
    assert!(v.as_slice().is_none());

    let mut vm = VectorViewMut::from_slice(&mut data).into_reverse();
    vm[0] = 500;
    vm[4] = 100;

    assert_eq!(data, [100, 20, 30, 40, 500]);

    let stepped = VectorView::from_strided_with_origin(&data, 4, 3, -2).unwrap();

    assert_eq!(
        stepped.iter().copied().collect::<Vec<_>>(),
        vec![500, 30, 100]
    );
}

#[test]
fn negative_stride_rows_columns_double_ended_iteration() {
    let mut data: Vec<i32> = (0..12).collect();
    let mut view = MatrixViewMut::from_row_major(&mut data, 3, 4)
        .unwrap()
        .into_reverse_rows()
        .into_reverse_cols();

    // Logical rows are [11,10,9,8], [7,6,5,4], [3,2,1,0].
    assert_eq!(
        view.row(0).unwrap().iter().copied().collect::<Vec<_>>(),
        vec![11, 10, 9, 8]
    );
    assert_eq!(
        view.column(1).unwrap().iter().copied().collect::<Vec<_>>(),
        vec![10, 6, 2]
    );

    // Double-ended mutable iteration yields disjoint elements from both ends.
    let mut iter = view.iter_mut();
    let front = iter.next().unwrap();
    let back = iter.next_back().unwrap();

    *front += 100;
    *back += 200;
    drop(iter);

    assert_eq!(view[(0, 0)], 111);
    assert_eq!(view[(2, 3)], 200);

    // Mutable into_rows on reversed matrix yields disjoint rows.
    for (r, mut row) in view.into_rows().enumerate() {
        row[0] = (r as i32 + 1) * -10;
    }

    assert_eq!(data[0], 200);
    assert_eq!(data[11], -10);
    assert_eq!(data[7], -20);
    assert_eq!(data[3], -30);
}

#[test]
fn exclusive_views_reject_broadcasts_but_shared_views_allow_them() {
    let mut data = [1, 2];
    let repeated = MatrixView::from_strided(&data, 2, 2, 0, 1).unwrap();

    assert_eq!(repeated.iter().copied().collect::<Vec<_>>(), [1, 2, 1, 2]);
    assert!(matches!(
        MatrixViewMut::from_strided(&mut data, 2, 2, 0, 1),
        Err(ShapeError::Layout(LayoutError::OverlappingElements))
    ));
}

#[test]
fn empty_splits_and_invalid_ranges_preserve_the_storage() {
    let mut data = [0; 6];
    let view = MatrixViewMut::from_row_major(&mut data, 2, 3).unwrap();
    let (mut empty, mut full) = view.into_reverse_cols().split_at_columns(0).unwrap();

    assert_eq!(empty.shape(), (2, 0));
    assert!(empty.iter_mut().next().is_none());
    assert!(full.slice_mut(0..3, 0..1).is_err());
    assert!(full.slice_with_step(0..2, 0..3, (0, 1)).is_err());

    let (mut left, mut right) = full.split_at_columns(1).unwrap();
    left.fill(1);
    right.fill(2);

    assert_eq!(data, [2, 2, 1, 2, 2, 1]);
}

#[test]
fn single_column_and_zero_extent_leading_dimensions() {
    let v = [10, 20, 30];
    let col = VectorView::from_slice(&v).as_matrix();

    assert_eq!(col.col_major_leading_dimension(), Some(3));
    assert_eq!(col.row_major_leading_dimension(), Some(1));

    let strided_col = VectorView::from_strided(&v, 3, 1).unwrap().as_matrix();

    assert_eq!(strided_col.col_major_leading_dimension(), Some(3));
    assert_eq!(strided_col.row_major_leading_dimension(), Some(1));

    assert_eq!(Layout::try_col_major(0, 5).unwrap().col_major_ld(), Some(1));
    assert_eq!(Layout::try_col_major(0, 5).unwrap().row_major_ld(), None);
    assert_eq!(Layout::try_row_major(5, 0).unwrap().row_major_ld(), Some(1));
    assert_eq!(Layout::try_row_major(5, 0).unwrap().col_major_ld(), None);

    // Singleton axes sliced from reversed views remain contiguous and BLAS-compatible.
    let col_maj = MatrixView::from_strided(&[1, 2, 3, 4], 2, 2, 1, 2).unwrap();
    let rev_col = col_maj.reverse_cols().column(0).unwrap().as_matrix();

    assert_eq!(rev_col.as_row_major_slice(), Some(&[3, 4][..]));
    assert_eq!(rev_col.row_major_leading_dimension(), Some(1));
    assert_eq!(rev_col.col_major_leading_dimension(), Some(2));

    let row_maj = MatrixView::from_row_major(&[1, 2, 3, 4], 2, 2).unwrap();
    let rev_row = row_maj.reverse_rows().row(0).unwrap().as_matrix();

    assert_eq!(rev_row.as_row_major_slice(), Some(&[3, 4][..]));
    assert_eq!(rev_row.row_major_leading_dimension(), Some(1));
    assert_eq!(rev_row.col_major_leading_dimension(), Some(2));

    // Checked layout slicing, axis validation, and negative-stride origin bounds.
    assert_eq!(
        Layout::strided(10, 10, isize::MAX, 1),
        Err(ShapeError::Layout(LayoutError::StrideOverflow))
    );
    assert!(matches!(
        Layout::try_row_major(2, 5).unwrap().check_index(2, 0),
        Err(ShapeError::IndexOutOfBounds {
            axis: 2,
            len: 0,
            ..
        })
    ));
    assert!(matches!(
        Layout::try_row_major(2, 5).unwrap().split(2, 1),
        Err(ShapeError::InvalidSlice {
            axis: 2,
            len: 0,
            ..
        })
    ));

    match Layout::strided(6, 1, -1, 0)
        .unwrap()
        .validate_with_origin(0, 10, false)
    {
        Err(LayoutError::ViewOutOfBounds { required, actual }) => assert!(required > actual),
        other => panic!("expected ViewOutOfBounds, got {other:?}"),
    }
}

#[test]
fn shape_and_layout_errors_are_distinct() {
    assert!(matches!(
        Shape::new(usize::MAX, 2),
        Err(ShapeError::DimensionOverflow { .. })
    ));

    let shape = Shape::new(3, 4).unwrap();

    assert_eq!(shape.len(), 12);
    assert_eq!(
        Layout::new(
            shape,
            Strides {
                row: isize::MAX,
                col: 1
            }
        ),
        Err(LayoutError::StrideOverflow)
    );

    let layout = Layout::new(shape, Strides { row: 0, col: 1 }).unwrap();

    assert_eq!(
        layout.validate(4, true),
        Err(LayoutError::OverlappingElements)
    );
    assert_eq!(layout.validate(4, false), Ok(()));
    assert_eq!(layout.transpose().shape(), shape.transpose());
    assert_eq!(layout.transpose().strides(), Strides { row: 1, col: 0 });
}

#[test]
fn diagonals_preserve_reversals_broadcasts_and_sibling_borrows() {
    let mut data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut matrix = MatrixViewMut::from_col_major(&mut data, 3, 4).unwrap();

    assert_eq!(
        matrix.diagonal().iter().copied().collect::<Vec<_>>(),
        [1, 5, 9]
    );

    matrix.reverse_rows_mut().diagonal_mut().fill(-1);

    let (a, b) = matrix.split_at_columns(2).unwrap();
    let mut d = a.into_diagonal();
    let mut e = b.into_diagonal();

    d[0] = 100;
    e[1] = 200;

    assert_eq!(data, [100, 2, -1, 4, -1, 6, -1, 8, 9, 10, 200, 12]);

    let repeat = MatrixView::from_strided(&data, 3, 4, 0, 0).unwrap();

    assert_eq!(
        repeat.diagonal().iter().copied().collect::<Vec<_>>(),
        [100; 3]
    );

    let empty = MatrixView::<u8>::from_row_major(&[], 0, 2).unwrap();

    assert!(empty.diagonal().is_empty());

    let single = MatrixView::from_strided(&data, 1, 1, isize::MAX, isize::MAX).unwrap();

    assert_eq!(single.diagonal()[0], 100);
}

#[test]
fn signed_span_survives_axis_reversal() {
    let shape = Shape::new(2, 2).unwrap();
    let strides = Strides {
        row: -isize::MAX,
        col: 1,
    };

    assert_eq!(
        Layout::new(shape, strides),
        Err(LayoutError::StrideOverflow)
    );

    let strides = Strides {
        row: 1 - isize::MAX,
        col: 1,
    };

    let layout = Layout::new(shape, strides).unwrap();
    let (_, reversed) = layout.reverse_rows();

    assert_eq!(reversed.diagonal().index(1, 0), Ok(isize::MAX));
    assert_eq!(reversed.offset_bounds(), Ok((0, isize::MAX)));
}

#[test]
fn rectangular_buffers_have_explicit_storage_order() {
    let mut data = [1, 4, 2, 5, 3, 6];
    let mut col = MatrixViewMut::from_col_major(&mut data, 2, 3).unwrap();

    assert_eq!(col[(0, 1)], 2);
    assert!(col.as_row_major_slice_mut().is_none());

    col.as_col_major_slice_mut().unwrap()[2] = 7;

    assert_eq!(col[(0, 1)], 7);

    let row = MatrixView::from_row_major(&[1, 7, 3, 4, 5, 6], 2, 3).unwrap();

    assert!(row.as_col_major_slice().is_none());
    assert_eq!(row[(0, 1)], col[(0, 1)]);
}

#[test]
fn layout_errors_refer_to_the_callers_coordinates() {
    use broomstick_views::{MatrixLayout, MatrixView, MatrixViewMut, ShapeError};

    let overflow = ShapeError::DimensionOverflow {
        rows: usize::MAX,
        cols: 2,
    };
    let mut buffer = [1];

    assert_eq!(
        MatrixView::from_col_major(&buffer, usize::MAX, 2).unwrap_err(),
        overflow
    );
    assert_eq!(
        MatrixViewMut::from_col_major(&mut buffer, usize::MAX, 2).unwrap_err(),
        overflow
    );

    let layout = MatrixLayout::col_major(2, 3, 4).unwrap();

    assert_eq!(layout.index(1, 2), Ok(9));
    assert_eq!(
        layout.index(2, 0),
        Err(ShapeError::IndexOutOfBounds {
            axis: 0,
            index: 2,
            len: 2
        })
    );
    assert_eq!(
        layout.layout().index(1, 3),
        Err(ShapeError::IndexOutOfBounds {
            axis: 1,
            index: 3,
            len: 3
        })
    );
}

#[test]
fn vector_views_convert_from_slices() {
    let mut data = [10, 20, 30];
    let view: VectorView<'_, i32> = data.as_slice().into();

    assert_eq!(view.len(), 3);
    assert_eq!(view.as_slice(), Some(&[10, 20, 30][..]));

    let mut mut_view = VectorViewMut::from(data.as_mut_slice());
    mut_view[1] = 25;

    assert_eq!(data, [10, 25, 30]);
}

#[test]
fn split_quadrants_partitions_shared_and_mutable_matrices() {
    let mut data: [i32; 12] = core::array::from_fn(|i| i as i32);

    // Shared 3x4 matrix split at (1, 2).
    let view = MatrixView::from_row_major(&data, 3, 4).unwrap();
    let ((tl, tr), (bl, br)) = view.split_quadrants(1, 2).unwrap();

    assert_eq!(tl.shape(), (1, 2));
    assert_eq!(tr.shape(), (1, 2));
    assert_eq!(bl.shape(), (2, 2));
    assert_eq!(br.shape(), (2, 2));
    assert_eq!(tl[(0, 1)], 1);
    assert_eq!(tr[(0, 0)], 2);
    assert_eq!(bl[(1, 0)], 8);
    assert_eq!(br[(1, 1)], 11);

    // Boundary splits allow empty quadrants and reject out-of-bounds indices.
    let ((e_tl, _), (_, e_br)) = view.split_quadrants(0, 4).unwrap();
    assert_eq!(e_tl.shape(), (0, 4));
    assert_eq!(e_br.shape(), (3, 0));
    assert!(view.split_quadrants(4, 2).is_err());
    assert!(view.split_quadrants(0, 5).is_err());

    // Mutable quadrants are disjoint and writable concurrently.
    let mview = MatrixViewMut::from_row_major(&mut data, 3, 4).unwrap();
    let ((mut tl, mut tr), (mut bl, mut br)) = mview.split_quadrants(1, 2).unwrap();

    tl[(0, 0)] = 100;
    tr[(0, 1)] = 200;
    bl[(1, 0)] = 300;
    br[(1, 1)] = 400;

    assert_eq!(data[0], 100);
    assert_eq!(data[3], 200);
    assert_eq!(data[8], 300);
    assert_eq!(data[11], 400);
}
