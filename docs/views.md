Borrowed matrix and vector views with signed strides.

Enable `views`. Transposing a view changes its shape and strides without
copying any elements. Use `get` to handle an index that may be out of range.

```rust
use broomstick::views::MatrixView;

fn main() -> Result<(), broomstick::views::ShapeError> {
    let matrix = MatrixView::from_row_major(&[1, 2, 3, 4, 5, 6], 2, 3)?;
    assert_eq!(matrix.transpose().get(2, 1), Some(&6));
    Ok(())
}
```
