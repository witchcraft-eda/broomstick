//! Disjoint row-chunk, column-chunk, and 2D tile partitioners for matrix views.

use core::iter::FusedIterator;

use super::{MatrixView, MatrixViewMut};
use crate::layout::ShapeError;

/// Shared iterator over disjoint horizontal strips of up to `chunk_rows` rows.
#[derive(Clone, Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct RowChunks<'a, T> {
    remaining: Option<MatrixView<'a, T>>,
    chunk_rows: usize,
}

/// Shared iterator over disjoint vertical strips of up to `chunk_cols` columns.
#[derive(Clone, Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct ColChunks<'a, T> {
    remaining: Option<MatrixView<'a, T>>,
    chunk_cols: usize,
}

/// Shared iterator over disjoint 2D tiles of shape at most `(tile_rows, tile_cols)` in row-major tile order.
#[derive(Clone, Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct Tiles<'a, T> {
    row_bands: RowChunks<'a, T>,
    front_cols: Option<ColChunks<'a, T>>,
    back_cols: Option<ColChunks<'a, T>>,
    tile_cols: usize,
    remaining_tiles: usize,
}

/// Disjoint mutable iterator over horizontal strips of up to `chunk_rows` rows.
#[derive(Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct RowChunksMut<'a, T> {
    remaining: Option<MatrixViewMut<'a, T>>,
    chunk_rows: usize,
}

/// Disjoint mutable iterator over vertical strips of up to `chunk_cols` columns.
#[derive(Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct ColChunksMut<'a, T> {
    remaining: Option<MatrixViewMut<'a, T>>,
    chunk_cols: usize,
}

/// Disjoint mutable iterator over 2D tiles of shape at most `(tile_rows, tile_cols)` in row-major tile order.
#[derive(Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct TilesMut<'a, T> {
    row_bands: RowChunksMut<'a, T>,
    front_cols: Option<ColChunksMut<'a, T>>,
    back_cols: Option<ColChunksMut<'a, T>>,
    tile_cols: usize,
    remaining_tiles: usize,
}

macro_rules! impl_strip_iter {
    ($iter:ident, $view:ty, $field:ident, $extent:ident, $split:ident) => {
        impl<'a, T> $iter<'a, T> {
            #[inline]
            pub(crate) fn new(view: $view, chunk: usize) -> Result<Self, ShapeError> {
                if chunk == 0 {
                    return Err(ShapeError::InvalidStep);
                }

                let remaining = if view.$extent() == 0 {
                    None
                } else {
                    Some(view)
                };

                Ok(Self {
                    remaining,
                    $field: chunk,
                })
            }
        }

        impl<'a, T> Iterator for $iter<'a, T> {
            type Item = $view;

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                let view = self.remaining.take()?;
                let total = view.$extent();

                if total == 0 {
                    return None;
                }

                let take = self.$field.min(total);

                let (head, tail) = view.$split(take).ok()?;

                if tail.$extent() > 0 {
                    self.remaining = Some(tail);
                }

                Some(head)
            }

            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                let n = self.len();
                (n, Some(n))
            }

            #[inline]
            fn count(self) -> usize {
                self.len()
            }
        }

        impl<T> DoubleEndedIterator for $iter<'_, T> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                let view = self.remaining.take()?;
                let total = view.$extent();

                if total == 0 {
                    return None;
                }

                let rem = total % self.$field;
                let take = if rem == 0 { self.$field } else { rem };
                let split_at = total - take;

                let (head, tail) = view.$split(split_at).ok()?;

                if head.$extent() > 0 {
                    self.remaining = Some(head);
                }

                Some(tail)
            }
        }

        impl<T> ExactSizeIterator for $iter<'_, T> {
            #[inline]
            fn len(&self) -> usize {
                match &self.remaining {
                    Some(view) => view.$extent().div_ceil(self.$field),
                    None => 0,
                }
            }
        }

        impl<T> FusedIterator for $iter<'_, T> {}
    };
}

impl_strip_iter!(
    RowChunks,
    MatrixView<'a, T>,
    chunk_rows,
    nrows,
    split_at_rows
);
impl_strip_iter!(
    ColChunks,
    MatrixView<'a, T>,
    chunk_cols,
    ncols,
    split_at_columns
);
impl_strip_iter!(
    RowChunksMut,
    MatrixViewMut<'a, T>,
    chunk_rows,
    nrows,
    split_at_rows
);
impl_strip_iter!(
    ColChunksMut,
    MatrixViewMut<'a, T>,
    chunk_cols,
    ncols,
    split_at_columns
);

macro_rules! impl_tiles_iter {
    ($iter:ident, $row_iter:ident, $col_iter:ident, $view:ty) => {
        impl<'a, T> $iter<'a, T> {
            #[inline]
            pub(crate) fn new(
                view: $view,
                tile_rows: usize,
                tile_cols: usize,
            ) -> Result<Self, ShapeError> {
                if tile_rows == 0 || tile_cols == 0 {
                    return Err(ShapeError::InvalidStep);
                }

                let (rows, cols) = view.shape();

                if rows == 0 || cols == 0 {
                    let row_bands = $row_iter {
                        remaining: None,
                        chunk_rows: tile_rows,
                    };

                    return Ok(Self {
                        row_bands,
                        front_cols: None,
                        back_cols: None,
                        tile_cols,
                        remaining_tiles: 0,
                    });
                }

                let remaining_tiles = rows.div_ceil(tile_rows) * cols.div_ceil(tile_cols);
                let row_bands = $row_iter::new(view, tile_rows)?;

                Ok(Self {
                    row_bands,
                    front_cols: None,
                    back_cols: None,
                    tile_cols,
                    remaining_tiles,
                })
            }
        }

        impl<'a, T> Iterator for $iter<'a, T> {
            type Item = $view;

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                loop {
                    if let Some(cols) = self.front_cols.as_mut() {
                        if let Some(tile) = cols.next() {
                            self.remaining_tiles -= 1;
                            return Some(tile);
                        }

                        self.front_cols = None;
                    }

                    if let Some(band) = self.row_bands.next() {
                        self.front_cols = $col_iter::new(band, self.tile_cols).ok();
                        continue;
                    }

                    if let Some(cols) = self.back_cols.as_mut() {
                        if let Some(tile) = cols.next() {
                            self.remaining_tiles -= 1;
                            return Some(tile);
                        }

                        self.back_cols = None;
                    }

                    return None;
                }
            }

            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                (self.remaining_tiles, Some(self.remaining_tiles))
            }

            #[inline]
            fn count(self) -> usize {
                self.remaining_tiles
            }
        }

        impl<T> DoubleEndedIterator for $iter<'_, T> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                loop {
                    if let Some(cols) = self.back_cols.as_mut() {
                        if let Some(tile) = cols.next_back() {
                            self.remaining_tiles -= 1;
                            return Some(tile);
                        }

                        self.back_cols = None;
                    }

                    if let Some(band) = self.row_bands.next_back() {
                        self.back_cols = $col_iter::new(band, self.tile_cols).ok();
                        continue;
                    }

                    if let Some(cols) = self.front_cols.as_mut() {
                        if let Some(tile) = cols.next_back() {
                            self.remaining_tiles -= 1;
                            return Some(tile);
                        }

                        self.front_cols = None;
                    }

                    return None;
                }
            }
        }

        impl<T> ExactSizeIterator for $iter<'_, T> {
            #[inline]
            fn len(&self) -> usize {
                self.remaining_tiles
            }
        }

        impl<T> FusedIterator for $iter<'_, T> {}
    };
}

impl_tiles_iter!(Tiles, RowChunks, ColChunks, MatrixView<'a, T>);
impl_tiles_iter!(TilesMut, RowChunksMut, ColChunksMut, MatrixViewMut<'a, T>);

impl<'a, T> MatrixView<'a, T> {
    /// Partition the matrix into disjoint horizontal strips of at most `chunk_rows` rows.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_rows == 0`.
    #[inline]
    pub fn row_chunks(self, chunk_rows: usize) -> Result<RowChunks<'a, T>, ShapeError> {
        RowChunks::new(self, chunk_rows)
    }

    /// Partition the matrix into disjoint vertical strips of at most `chunk_cols` columns.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_cols == 0`.
    #[inline]
    pub fn col_chunks(self, chunk_cols: usize) -> Result<ColChunks<'a, T>, ShapeError> {
        ColChunks::new(self, chunk_cols)
    }

    /// Partition the matrix into disjoint 2D tiles of shape at most `(bm, bn)` in row-major tile order.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `bm == 0` or `bn == 0`.
    #[inline]
    pub fn tiles(self, bm: usize, bn: usize) -> Result<Tiles<'a, T>, ShapeError> {
        Tiles::new(self, bm, bn)
    }
}

impl<'a, T> MatrixViewMut<'a, T> {
    /// Partition the matrix into shared horizontal strips of at most `chunk_rows` rows.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_rows == 0`.
    #[inline]
    pub fn row_chunks(&self, chunk_rows: usize) -> Result<RowChunks<'_, T>, ShapeError> {
        self.as_view().row_chunks(chunk_rows)
    }

    /// Partition the matrix into shared vertical strips of at most `chunk_cols` columns.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_cols == 0`.
    #[inline]
    pub fn col_chunks(&self, chunk_cols: usize) -> Result<ColChunks<'_, T>, ShapeError> {
        self.as_view().col_chunks(chunk_cols)
    }

    /// Partition the matrix into shared 2D tiles of shape at most `(bm, bn)`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `bm == 0` or `bn == 0`.
    #[inline]
    pub fn tiles(&self, bm: usize, bn: usize) -> Result<Tiles<'_, T>, ShapeError> {
        self.as_view().tiles(bm, bn)
    }

    /// Borrow disjoint mutable horizontal strips of at most `chunk_rows` rows.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_rows == 0`.
    #[inline]
    pub fn row_chunks_mut(&mut self, chunk_rows: usize) -> Result<RowChunksMut<'_, T>, ShapeError> {
        self.reborrow().into_row_chunks_mut(chunk_rows)
    }

    /// Consume the view and yield disjoint mutable horizontal strips with lifetime `'a`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_rows == 0`.
    #[inline]
    pub fn into_row_chunks_mut(self, chunk_rows: usize) -> Result<RowChunksMut<'a, T>, ShapeError> {
        RowChunksMut::new(self, chunk_rows)
    }

    /// Borrow disjoint mutable vertical strips of at most `chunk_cols` columns.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_cols == 0`.
    #[inline]
    pub fn col_chunks_mut(&mut self, chunk_cols: usize) -> Result<ColChunksMut<'_, T>, ShapeError> {
        self.reborrow().into_col_chunks_mut(chunk_cols)
    }

    /// Consume the view and yield disjoint mutable vertical strips with lifetime `'a`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `chunk_cols == 0`.
    #[inline]
    pub fn into_col_chunks_mut(self, chunk_cols: usize) -> Result<ColChunksMut<'a, T>, ShapeError> {
        ColChunksMut::new(self, chunk_cols)
    }

    /// Borrow disjoint mutable 2D tiles of shape at most `(bm, bn)` in row-major tile order.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `bm == 0` or `bn == 0`.
    #[inline]
    pub fn tiles_mut(&mut self, bm: usize, bn: usize) -> Result<TilesMut<'_, T>, ShapeError> {
        self.reborrow().into_tiles_mut(bm, bn)
    }

    /// Consume the view and yield disjoint mutable 2D tiles with lifetime `'a`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidStep`] if `bm == 0` or `bn == 0`.
    #[inline]
    pub fn into_tiles_mut(self, bm: usize, bn: usize) -> Result<TilesMut<'a, T>, ShapeError> {
        TilesMut::new(self, bm, bn)
    }
}
