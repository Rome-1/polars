//! kernels that combine take and aggregations.
mod boolean;
mod var;

pub use boolean::*;
use num_traits::{NumCast, ToPrimitive};
use polars_utils::IdxSize;
pub use var::*;

use crate::array::{Array, BinaryViewArray, BooleanArray, PrimitiveArray};
use crate::types::NativeType;

/// Software prefetch hint for read of `ptr`, targeting L1 cache.
///
/// On x86_64 this lowers to `PREFETCHT0`. On other targets this is a no-op.
/// Safe to call with any pointer (including out-of-bounds): prefetch never
/// faults. Used to hide load latency for indirect (gather) loads driven by
/// an indices slice in take_agg kernels.
#[inline(always)]
fn prefetch_l1<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // No-op on non-x86_64 targets. Touch the pointer to avoid an
        // unused-variable lint.
        let _ = ptr;
    }
}

/// Distance (in elements) we prefetch ahead of the current load.
///
/// Each indirect load brings in a 64B cache line. On Ice Lake L1d is 48KiB
/// (~768 lines), so prefetching 8 elements ahead (~512B / 8 lines into a
/// u64 destination) sits well within L1 reach. Going beyond 16 risks
/// evicting in-use lines. Codex refine: 8 is the conservative pick.
const PREFETCH_DISTANCE: usize = 8;

/// Take kernel for single chunk without nulls and an iterator as index.
/// # Safety
/// caller must ensure iterators indexes are in bounds
#[inline]
pub unsafe fn take_agg_no_null_primitive_iter_unchecked<
    T: NativeType + ToPrimitive,
    TOut: NumCast + NativeType,
    I: IntoIterator<Item = usize>,
    F: Fn(TOut, TOut) -> TOut,
>(
    arr: &PrimitiveArray<T>,
    indices: I,
    f: F,
) -> Option<TOut> {
    debug_assert!(arr.null_count() == 0);
    let array_values = arr.values().as_slice();

    indices
        .into_iter()
        .map(|idx| TOut::from(*array_values.get_unchecked(idx)).unwrap_unchecked())
        .reduce(f)
}

/// Slice-specialized variant of [`take_agg_no_null_primitive_iter_unchecked`]
/// for `&[IdxSize]` indices. Issues an L1 prefetch on `indices[i + PREFETCH_DISTANCE]`
/// each step and maintains 4 partial accumulators that are combined at the end.
///
/// **Invariant**: `f` MUST be associative. This kernel is only valid for the
/// associative reducers used by `agg_sum`/`agg_min`/`agg_max` (+, min, max).
/// Non-associative `f` will produce non-deterministic results because of the
/// partitioned partial reduction.
///
/// # Safety
/// caller must ensure every `idx` in `indices` is `< arr.len()`.
#[inline]
pub unsafe fn take_agg_no_null_primitive_slice_unchecked<
    T: NativeType + ToPrimitive,
    TOut: NumCast + NativeType,
    F: Fn(TOut, TOut) -> TOut,
>(
    arr: &PrimitiveArray<T>,
    indices: &[IdxSize],
    f: F,
) -> Option<TOut> {
    debug_assert!(arr.null_count() == 0);
    let array_values = arr.values().as_slice();
    let n = indices.len();
    if n == 0 {
        return None;
    }

    // Helper: load+cast a single value at indices[k].
    #[inline(always)]
    unsafe fn load<T: NativeType + ToPrimitive, TOut: NumCast + NativeType>(
        array_values: &[T],
        indices: &[IdxSize],
        k: usize,
    ) -> TOut {
        let idx = *indices.get_unchecked(k) as usize;
        TOut::from(*array_values.get_unchecked(idx)).unwrap_unchecked()
    }

    // Below 4 elements or below the unroll threshold, fall back to the
    // straight-line reduce — unrolling overhead dominates on tiny groups.
    if n < 4 + PREFETCH_DISTANCE {
        let mut acc = load::<T, TOut>(array_values, indices, 0);
        for k in 1..n {
            acc = f(acc, load::<T, TOut>(array_values, indices, k));
        }
        return Some(acc);
    }

    // 4-way unrolled partial accumulators.
    let mut a0 = load::<T, TOut>(array_values, indices, 0);
    let mut a1 = load::<T, TOut>(array_values, indices, 1);
    let mut a2 = load::<T, TOut>(array_values, indices, 2);
    let mut a3 = load::<T, TOut>(array_values, indices, 3);

    let unroll_end = n - (n % 4);
    let mut i = 4;
    while i < unroll_end {
        // Prefetch the cache line for the indirect load PREFETCH_DISTANCE ahead.
        // We index `indices` (then deref into array_values), so the productive
        // prefetch is on the *array_values* slot. Probe up to 4 lanes ahead so
        // each of the 4 partial chains gets a hint.
        let p_base = i + PREFETCH_DISTANCE;
        if p_base + 3 < n {
            let p0 = *indices.get_unchecked(p_base) as usize;
            let p1 = *indices.get_unchecked(p_base + 1) as usize;
            let p2 = *indices.get_unchecked(p_base + 2) as usize;
            let p3 = *indices.get_unchecked(p_base + 3) as usize;
            prefetch_l1(array_values.as_ptr().add(p0));
            prefetch_l1(array_values.as_ptr().add(p1));
            prefetch_l1(array_values.as_ptr().add(p2));
            prefetch_l1(array_values.as_ptr().add(p3));
        }

        a0 = f(a0, load::<T, TOut>(array_values, indices, i));
        a1 = f(a1, load::<T, TOut>(array_values, indices, i + 1));
        a2 = f(a2, load::<T, TOut>(array_values, indices, i + 2));
        a3 = f(a3, load::<T, TOut>(array_values, indices, i + 3));
        i += 4;
    }

    // Combine partials (associative-only).
    let mut acc = f(f(a0, a1), f(a2, a3));

    // Tail.
    while i < n {
        acc = f(acc, load::<T, TOut>(array_values, indices, i));
        i += 1;
    }

    Some(acc)
}

/// Take kernel for single chunk and an iterator as index.
/// # Safety
/// caller must ensure iterators indexes are in bounds
#[inline]
pub unsafe fn take_agg_primitive_iter_unchecked<
    T: NativeType,
    I: IntoIterator<Item = usize>,
    F: Fn(T, T) -> T,
>(
    arr: &PrimitiveArray<T>,
    indices: I,
    f: F,
) -> Option<T> {
    let array_values = arr.values().as_slice();
    let validity = arr.validity().unwrap();

    indices
        .into_iter()
        .filter(|&idx| validity.get_bit_unchecked(idx))
        .map(|idx| *array_values.get_unchecked(idx))
        .reduce(f)
}

/// Take kernel for single chunk and an iterator as index.
/// # Safety
/// caller must enure iterators indexes are in bounds
#[inline]
pub unsafe fn take_agg_primitive_iter_unchecked_count_nulls<
    T: NativeType + ToPrimitive,
    TOut: NumCast + NativeType,
    I: IntoIterator<Item = usize>,
    F: Fn(TOut, TOut) -> TOut,
>(
    arr: &PrimitiveArray<T>,
    indices: I,
    f: F,
    init: TOut,
    len: IdxSize,
) -> Option<(TOut, IdxSize)> {
    let array_values = arr.values().as_slice();
    let validity = arr.validity().expect("null buffer should be there");

    let mut null_count = 0 as IdxSize;
    let out = indices.into_iter().fold(init, |acc, idx| {
        if validity.get_bit_unchecked(idx) {
            f(
                acc,
                NumCast::from(*array_values.get_unchecked(idx)).unwrap_unchecked(),
            )
        } else {
            null_count += 1;
            acc
        }
    });
    if null_count == len {
        None
    } else {
        Some((out, null_count))
    }
}

/// Slice-specialized variant of
/// [`take_agg_primitive_iter_unchecked_count_nulls`] for `&[IdxSize]` indices.
/// Issues an L1 prefetch on `indices[i + PREFETCH_DISTANCE]` each step.
///
/// Unlike the no-null path, this does NOT 4-way unroll: null-masking
/// introduces a per-element branch that breaks clean partial accumulators
/// and the order of `f` calls would need to match the iterator path for
/// non-associative `f`. We just keep the prefetch hint here.
///
/// # Safety
/// caller must ensure every `idx` in `indices` is `< arr.len()`.
#[inline]
pub unsafe fn take_agg_primitive_slice_unchecked_count_nulls<
    T: NativeType + ToPrimitive,
    TOut: NumCast + NativeType,
    F: Fn(TOut, TOut) -> TOut,
>(
    arr: &PrimitiveArray<T>,
    indices: &[IdxSize],
    f: F,
    init: TOut,
    len: IdxSize,
) -> Option<(TOut, IdxSize)> {
    let array_values = arr.values().as_slice();
    let validity = arr.validity().expect("null buffer should be there");

    let mut null_count = 0 as IdxSize;
    let mut acc = init;
    let n = indices.len();
    for k in 0..n {
        // Prefetch PREFETCH_DISTANCE ahead, if in range.
        let p = k + PREFETCH_DISTANCE;
        if p < n {
            let pi = *indices.get_unchecked(p) as usize;
            prefetch_l1(array_values.as_ptr().add(pi));
        }
        let idx = *indices.get_unchecked(k) as usize;
        if validity.get_bit_unchecked(idx) {
            acc = f(
                acc,
                NumCast::from(*array_values.get_unchecked(idx)).unwrap_unchecked(),
            );
        } else {
            null_count += 1;
        }
    }
    if null_count == len {
        None
    } else {
        Some((acc, null_count))
    }
}

/// Take kernel for single chunk and an iterator as index.
/// # Safety
/// caller must ensure iterators indexes are in bounds
#[inline]
pub unsafe fn take_agg_bin_iter_unchecked<
    'a,
    I: IntoIterator<Item = usize>,
    F: Fn(&'a [u8], &'a [u8]) -> &'a [u8],
>(
    arr: &'a BinaryViewArray,
    indices: I,
    f: F,
    len: IdxSize,
) -> Option<&'a [u8]> {
    let mut null_count = 0 as IdxSize;
    let validity = arr.validity().unwrap();

    let out = indices
        .into_iter()
        .map(|idx| {
            if validity.get_bit_unchecked(idx) {
                Some(arr.value_unchecked(idx))
            } else {
                None
            }
        })
        .reduce(|acc, opt_val| match (acc, opt_val) {
            (Some(acc), Some(str_val)) => Some(f(acc, str_val)),
            (_, None) => {
                null_count += 1;
                acc
            },
            (None, Some(str_val)) => Some(str_val),
        });
    if null_count == len {
        None
    } else {
        out.flatten()
    }
}

/// Take kernel for single chunk and an iterator as index.
/// # Safety
/// caller must ensure iterators indexes are in bounds
#[inline]
pub unsafe fn take_agg_bin_iter_unchecked_no_null<
    'a,
    I: IntoIterator<Item = usize>,
    F: Fn(&'a [u8], &'a [u8]) -> &'a [u8],
>(
    arr: &'a BinaryViewArray,
    indices: I,
    f: F,
) -> Option<&'a [u8]> {
    indices
        .into_iter()
        .map(|idx| arr.value_unchecked(idx))
        .reduce(|acc, str_val| f(acc, str_val))
}
