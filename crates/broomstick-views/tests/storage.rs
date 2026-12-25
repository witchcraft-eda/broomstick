use std::sync::Arc;

use broomstick_views::{MatrixLayout, MatrixStorage};

#[test]
fn padded_submatrices_keep_the_origin_and_parent_stride() {
    let layout = MatrixLayout::col_major(3, 3, 5).unwrap();
    let mut storage = MatrixStorage::new(layout, (0..15).collect::<Vec<_>>())
        .unwrap()
        .into_submatrix(1..3, 1..3)
        .unwrap();

    assert_eq!(storage.layout().offset(), 6);
    assert_eq!(storage[(1, 1)], 12);

    storage.view_mut()[(0, 1)] = 100;

    assert_eq!(storage.as_buffer()[11], 100);
    assert_eq!(storage.as_buffer()[9], 9);
    assert!(MatrixLayout::strided(3, 3, 1, 2).is_err());
    assert!(MatrixStorage::new(layout, vec![0; 14]).is_err());
}

#[test]
fn shared_storage_only_copies_on_write() {
    let layout = MatrixLayout::row_major(1, 2, 2).unwrap();
    let data = Arc::new(vec![2, 3].into_boxed_slice());
    let mut storage = MatrixStorage::new(layout, data.clone()).unwrap();

    assert!(storage.try_view_mut().is_none());

    storage.make_view_mut()[(0, 0)] = 7;

    assert_eq!(data[0], 2);
    assert_eq!(storage[(0, 0)], 7);
    assert!(storage.try_view_mut().is_some());
}

#[test]
fn resize_reuses_capacity_and_recovers_after_a_panic() {
    let mut storage =
        MatrixStorage::new(MatrixLayout::row_major(2, 2, 2).unwrap(), vec![1; 4]).unwrap();
    let ptr = storage.as_buffer().as_ptr();

    storage.resize_with(1, 3, |_, i| i).unwrap();

    assert_eq!(storage.as_buffer().as_ptr(), ptr);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        storage
            .resize_with(2, 2, |i, _| if i == 1 { panic!("stop") } else { i })
            .unwrap();
    }));

    assert!(result.is_err());
    assert!(storage.layout().is_empty());
    assert_eq!(storage.view().shape(), (0, 0));

    storage.resize_with(1, 1, |_, _| 42).unwrap();

    assert_eq!(storage[(0, 0)], 42);
}

#[test]
fn byte_capacity_overflow_preserves_the_previous_matrix() {
    use broomstick_views::ShapeError;

    let mut matrix = MatrixStorage::empty();
    matrix.resize_with(1, 1, |_, _| 42_u64).unwrap();

    let elements = isize::MAX as usize / size_of::<u64>() + 1;
    let err = ShapeError::AllocationFailed { elements };

    assert_eq!(
        matrix.resize_with(1, elements, |_, _| unreachable!()),
        Err(err.clone())
    );
    assert_eq!(
        matrix.resize_col_major_with(elements, 1, |_, _| unreachable!()),
        Err(err)
    );
    assert_eq!(matrix.layout().shape(), (1, 1));
    assert_eq!(matrix[(0, 0)], 42);
}

#[test]
fn packed_row_and_col_major_layouts_match_expected_orientation() {
    let row = MatrixLayout::packed_row_major(2, 3).unwrap();

    assert_eq!(row.shape(), (2, 3));
    assert_eq!(row.strides(), (3, 1));
    assert_eq!(row.buffer_len(), 6);
    assert_eq!(row.row_major_leading_dimension(), Some(3));
    assert_eq!(row.col_major_leading_dimension(), None);

    let col = MatrixLayout::packed_col_major(2, 3).unwrap();

    assert_eq!(col.shape(), (2, 3));
    assert_eq!(col.strides(), (1, 2));
    assert_eq!(col.buffer_len(), 6);
    assert_eq!(col.col_major_leading_dimension(), Some(2));
    assert_eq!(col.row_major_leading_dimension(), None);

    let data = [1, 2, 3, 4, 5, 6];
    let row_view = row.view(&data).unwrap();
    let col_view = col.view(&data).unwrap();

    assert_eq!(row_view[(1, 0)], 4);
    assert_eq!(col_view[(1, 0)], 2);
    assert_eq!(col_view[(0, 1)], 3);

    let empty_row = MatrixLayout::packed_row_major(0, 5).unwrap();
    let empty_col = MatrixLayout::packed_col_major(5, 0).unwrap();

    assert_eq!(empty_row.buffer_len(), 0);
    assert_eq!(empty_col.buffer_len(), 0);
}
