use core::iter::FusedIterator;

use super::{MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter, ViewIterMut};

macro_rules! forward_iterator {
    ($name:ident, $item:ty) => {
        impl<T> core::fmt::Debug for $name<'_, T> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("remaining", &self.len())
                    .finish_non_exhaustive()
            }
        }

        impl<'a, T> Iterator for $name<'a, T> {
            type Item = $item;

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                self.inner.next()
            }

            #[inline]
            fn nth(&mut self, n: usize) -> Option<Self::Item> {
                self.inner.nth(n)
            }

            #[inline]
            fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
                self.inner.fold(init, f)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.inner.size_hint()
            }

            fn count(self) -> usize {
                self.inner.count()
            }

            fn last(self) -> Option<Self::Item> {
                self.inner.last()
            }
        }

        impl<T> DoubleEndedIterator for $name<'_, T> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                self.inner.next_back()
            }

            #[inline]
            fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
                self.inner.nth_back(n)
            }
        }

        impl<T> ExactSizeIterator for $name<'_, T> {
            fn len(&self) -> usize {
                self.inner.len()
            }
        }

        impl<T> FusedIterator for $name<'_, T> {}
    };
}

forward_iterator!(ViewIter, &'a T);
forward_iterator!(ViewIterMut, &'a mut T);

impl<'a, T> IntoIterator for MatrixView<'a, T> {
    type Item = &'a T;
    type IntoIter = ViewIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for MatrixViewMut<'a, T> {
    type Item = &'a mut T;
    type IntoIter = ViewIterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        ViewIterMut {
            inner: self.borrow.elements(),
        }
    }
}

impl<'a, T> IntoIterator for VectorView<'a, T> {
    type Item = &'a T;
    type IntoIter = ViewIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for VectorViewMut<'a, T> {
    type Item = &'a mut T;
    type IntoIter = ViewIterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.into_matrix().into_iter()
    }
}

macro_rules! view_borrowed_iteration {
    ($shared:ident, $exclusive:ident) => {
        impl<'a, T> IntoIterator for &$shared<'a, T> {
            type Item = &'a T;
            type IntoIter = ViewIter<'a, T>;

            fn into_iter(self) -> Self::IntoIter {
                self.iter()
            }
        }

        impl<'a, 'b, T> IntoIterator for &'b $exclusive<'a, T> {
            type Item = &'b T;
            type IntoIter = ViewIter<'b, T>;

            fn into_iter(self) -> Self::IntoIter {
                self.iter()
            }
        }

        impl<'a, 'b, T> IntoIterator for &'b mut $exclusive<'a, T> {
            type Item = &'b mut T;
            type IntoIter = ViewIterMut<'b, T>;

            fn into_iter(self) -> Self::IntoIter {
                self.iter_mut()
            }
        }
    };
}

view_borrowed_iteration!(MatrixView, MatrixViewMut);
view_borrowed_iteration!(VectorView, VectorViewMut);

#[derive(Clone)]
pub(super) struct AxisViews<I, F> {
    inner: I,
    project: F,
}

pub(super) fn axis_views<I: Iterator, F: FnMut(I::Item) -> O, O>(
    inner: I,
    project: F,
) -> AxisViews<I, F> {
    AxisViews { inner, project }
}

impl<I: Iterator, F: FnMut(I::Item) -> O, O> Iterator for AxisViews<I, F> {
    type Item = O;

    fn next(&mut self) -> Option<O> {
        self.inner.next().map(&mut self.project)
    }

    fn nth(&mut self, n: usize) -> Option<O> {
        self.inner.nth(n).map(&mut self.project)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }

    fn count(self) -> usize {
        self.inner.count()
    }

    fn last(mut self) -> Option<O> {
        self.inner.last().map(&mut self.project)
    }
}

impl<I: DoubleEndedIterator, F: FnMut(I::Item) -> O, O> DoubleEndedIterator for AxisViews<I, F> {
    fn next_back(&mut self) -> Option<O> {
        self.inner.next_back().map(&mut self.project)
    }

    fn nth_back(&mut self, n: usize) -> Option<O> {
        self.inner.nth_back(n).map(&mut self.project)
    }
}

impl<I: ExactSizeIterator, F: FnMut(I::Item) -> O, O> ExactSizeIterator for AxisViews<I, F> {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<I: FusedIterator, F: FnMut(I::Item) -> O, O> FusedIterator for AxisViews<I, F> {}
