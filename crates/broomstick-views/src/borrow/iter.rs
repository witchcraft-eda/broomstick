//! Traverse only logical cells, keeping mutable front and back cursors disjoint.

use core::{iter::FusedIterator, ops::Range};

use super::{Exclusive, Shared};
use crate::layout::Layout;

impl<'a, T> Shared<'a, T> {
    #[inline]
    pub(crate) fn elements(self) -> Elements<'a, T> {
        let state = match self.as_slice() {
            Some(slice) => ElementsState::Contiguous(slice.iter()),
            None => ElementsState::Strided {
                remaining: Coordinates::new(self.layout),
                parent: self,
            },
        };

        Elements { state }
    }
}

impl<'a, T> Exclusive<'a, T> {
    #[inline]
    pub(crate) fn elements(self) -> ElementsMut<'a, T> {
        let len = self.layout.len();
        let state = if len == 0 {
            ElementsMutState::Contiguous([].iter_mut())
        } else if self.layout.contiguous() {
            // SAFETY: consumes self; borrows only non-empty contiguous logical elements.
            let slice = unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) };
            ElementsMutState::Contiguous(slice.iter_mut())
        } else {
            ElementsMutState::Strided {
                remaining: Coordinates::new(self.layout),
                parent: self,
            }
        };

        ElementsMut { state }
    }

    #[inline]
    pub(crate) fn axis(self, axis: usize) -> AxisMut<'a, T> {
        assert!(axis < 2);

        let len = if axis == 0 {
            self.layout.rows()
        } else {
            self.layout.cols()
        };

        AxisMut {
            parent: self,
            remaining: 0..len,
            axis,
        }
    }
}

pub(crate) struct Elements<'a, T> {
    state: ElementsState<'a, T>,
}

// Two inclusive cursors in logical row-major order. The shared count prevents
// the ends from crossing, including when nth and nth_back are interleaved.
// Only non-sequential jumps require division.
#[derive(Clone)]
struct Coordinates {
    front: (usize, usize),
    back: (usize, usize),
    len: usize,
}

impl Coordinates {
    fn new(layout: Layout) -> Self {
        Self {
            front: (0, 0),
            back: (
                layout.rows().saturating_sub(1),
                layout.cols().saturating_sub(1),
            ),
            len: layout.len(),
        }
    }

    #[inline]
    fn take(&mut self, cols: usize, n: usize, back: bool) -> Option<(usize, usize)> {
        if n >= self.len {
            self.len = 0;
            return None;
        }

        self.len -= n + 1;

        let cursor = if back {
            &mut self.back
        } else {
            &mut self.front
        };

        if n != 0 {
            let start = cursor.0 * cols + cursor.1;
            let index = if back { start - n } else { start + n };
            *cursor = (index / cols, index % cols);
        }

        let cell = *cursor;

        if back {
            if self.len != 0 {
                if cursor.1 == 0 {
                    cursor.0 -= 1;
                    cursor.1 = cols;
                }

                cursor.1 -= 1;
            }
        } else {
            cursor.1 += 1;

            if cursor.1 == cols {
                cursor.0 += 1;
                cursor.1 = 0;
            }
        }

        Some(cell)
    }
}

enum ElementsState<'a, T> {
    Contiguous(core::slice::Iter<'a, T>),
    Strided {
        parent: Shared<'a, T>,
        remaining: Coordinates,
    },
}

impl<T> Clone for Elements<'_, T> {
    fn clone(&self) -> Self {
        let state = match &self.state {
            ElementsState::Contiguous(iter) => ElementsState::Contiguous(iter.clone()),
            ElementsState::Strided { parent, remaining } => ElementsState::Strided {
                parent: *parent,
                remaining: remaining.clone(),
            },
        };

        Self { state }
    }
}

impl<'a, T> Iterator for Elements<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        match &mut self.state {
            ElementsState::Contiguous(iter) => iter.nth(n),
            ElementsState::Strided { parent, remaining } => {
                let (r, c) = remaining.take(parent.layout.cols(), n, false)?;
                parent.get(r, c)
            }
        }
    }

    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, mut acc: B, mut f: F) -> B {
        match self.state {
            ElementsState::Contiguous(iter) => iter.fold(acc, f),
            ElementsState::Strided { parent, remaining } => {
                // Keep the inner loop independent of the two cursors, including
                // after a caller has consumed a partial first or last row.
                let (mut row, mut col) = remaining.front;
                let mut left = remaining.len;

                while left != 0 {
                    let count = left.min(parent.layout.cols() - col);

                    for c in col..col + count {
                        acc = f(acc, parent.get(row, c).expect("validated logical extent"));
                    }

                    left -= count;
                    row += 1;
                    col = 0;
                }

                acc
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len(), Some(self.len()))
    }

    fn count(self) -> usize {
        self.len()
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
}

impl<T> DoubleEndedIterator for Elements<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.nth_back(0)
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        match &mut self.state {
            ElementsState::Contiguous(iter) => iter.nth_back(n),
            ElementsState::Strided { parent, remaining } => {
                let (r, c) = remaining.take(parent.layout.cols(), n, true)?;
                parent.get(r, c)
            }
        }
    }
}

impl<T> ExactSizeIterator for Elements<'_, T> {
    fn len(&self) -> usize {
        match &self.state {
            ElementsState::Contiguous(iter) => iter.len(),
            ElementsState::Strided { remaining, .. } => remaining.len,
        }
    }
}

impl<T> FusedIterator for Elements<'_, T> {}

pub(crate) struct ElementsMut<'a, T> {
    state: ElementsMutState<'a, T>,
}

enum ElementsMutState<'a, T> {
    Contiguous(core::slice::IterMut<'a, T>),
    Strided {
        parent: Exclusive<'a, T>,
        remaining: Coordinates,
    },
}

impl<'a, T> ElementsMut<'a, T> {
    #[inline]
    fn take(&mut self, n: usize, back: bool) -> Option<&'a mut T> {
        match &mut self.state {
            ElementsMutState::Contiguous(iter) => {
                if back {
                    iter.nth_back(n)
                } else {
                    iter.nth(n)
                }
            }
            ElementsMutState::Strided { parent, remaining } => {
                let (r, c) = remaining.take(parent.layout.cols(), n, back)?;
                let offset = parent.layout.index(r, c).ok()?;

                // SAFETY: each logical index is yielded at most once across mixed
                // front/back traversal; injectivity makes all yielded cells disjoint.
                Some(unsafe { &mut *parent.ptr.as_ptr().offset(offset) })
            }
        }
    }
}

impl<'a, T> Iterator for ElementsMut<'a, T> {
    type Item = &'a mut T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.take(0, false)
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.take(n, false)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len(), Some(self.len()))
    }

    fn count(self) -> usize {
        self.len()
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
}

impl<T> DoubleEndedIterator for ElementsMut<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.take(0, true)
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        self.take(n, true)
    }
}

impl<T> ExactSizeIterator for ElementsMut<'_, T> {
    fn len(&self) -> usize {
        match &self.state {
            ElementsMutState::Contiguous(iter) => iter.len(),
            ElementsMutState::Strided { remaining, .. } => remaining.len,
        }
    }
}

impl<T> FusedIterator for ElementsMut<'_, T> {}

pub(crate) struct AxisMut<'a, T> {
    parent: Exclusive<'a, T>,
    remaining: Range<usize>,
    axis: usize,
}

impl<'a, T> AxisMut<'a, T> {
    fn axis_view(&self, i: usize) -> Exclusive<'a, T> {
        let layout = self.parent.layout;
        let (offset, child) = if self.axis == 0 {
            layout.slice(i..i + 1, 0..layout.cols(), (1, 1))
        } else {
            layout.slice(0..layout.rows(), i..i + 1, (1, 1))
        }
        .expect("axis position is in bounds");

        // SAFETY: the parent is injective and each row/column index is removed
        // from `remaining` at most once.
        unsafe { self.parent.part(offset, child) }
    }
}

impl<'a, T> Iterator for AxisMut<'a, T> {
    type Item = Exclusive<'a, T>;

    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let i = self.remaining.nth(n)?;
        Some(self.axis_view(i))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.size_hint()
    }

    fn count(self) -> usize {
        self.remaining.len()
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
}

impl<T> DoubleEndedIterator for AxisMut<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let i = self.remaining.nth_back(n)?;
        Some(self.axis_view(i))
    }
}

impl<T> ExactSizeIterator for AxisMut<'_, T> {
    fn len(&self) -> usize {
        self.remaining.len()
    }
}

impl<T> FusedIterator for AxisMut<'_, T> {}
