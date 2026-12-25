# broomstick-views

Borrow strided matrices and vectors from slices (`MatrixView`, `VectorView`)
or wrap checked owned buffers (`MatrixStorage` under `alloc`). Transpose,
slice, or reverse views without copying elements. Supports `#![no_std]` with
optional `alloc` and `serde`.

```rust
use broomstick_views::MatrixView;

let matrix = MatrixView::from_row_major(&[1, 2, 3, 4, 5, 6], 2, 3).unwrap();
assert_eq!(matrix.transpose()[(2, 1)], 6);
```
