# broomstick-views

Borrow matrices and vectors from slices. Transpose, slice or reverse
a view without copying the elements.

```rust
use broomstick_views::MatrixView;

let matrix = MatrixView::from_row_major(&[1, 2, 3, 4, 5, 6], 2, 3).unwrap();
assert_eq!(matrix.transpose()[(2, 1)], 6);
```
