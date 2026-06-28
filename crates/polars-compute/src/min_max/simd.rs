use std::simd::prelude::*;
use std::simd::{LaneCount, SimdElement, SupportedLaneCount};

use arrow::array::PrimitiveArray;
use arrow::bitmap::bitmask::BitMask;
use arrow::bitmap::Bitmap;
use arrow::types::NativeType;
use polars_utils::min_max::MinMax;

use super::MinMaxKernel;

fn scalar_reduce_min_propagate_nan<T: MinMax + Copy, const N: usize>(arr: &[T; N]) -> T {
    let it = arr.iter().copied();
    it.reduce(MinMax::min_propagate_nan).unwrap()
}

fn scalar_reduce_max_propagate_nan<T: MinMax + Copy, const N: usize>(arr: &[T; N]) -> T {
    let it = arr.iter().copied();
    it.reduce(MinMax::max_propagate_nan).unwrap()
}

fn fold_agg_kernel<const N: usize, T, F>(
    arr: &[T],
    validity: Option<&Bitmap>,
    scalar_identity: T,
    mut simd_f: F,
) -> Option<Simd<T, N>>
where
    T: SimdElement + NativeType,
    F: FnMut(Simd<T, N>, Simd<T, N>) -> Simd<T, N>,
    LaneCount<N>: SupportedLaneCount,
{
    if arr.is_empty() {
        return None;
    }

    let identity = Simd::splat(scalar_identity);

    // Maintain 4 parallel accumulators to widen ILP across the chunk loop.
    // simd_f is min/max (or NaN-propagating variants), which are associative and
    // commutative — any input safely reduced through state_i for i in [0,4) yields
    // the same final scalar after merging.
    let mut state_0 = identity;
    let mut state_1 = identity;
    let mut state_2 = identity;
    let mut state_3 = identity;

    if let Some(valid) = validity {
        if valid.unset_bits() == arr.len() {
            return None;
        }

        let mask = BitMask::from_bitmap(valid);
        let num_chunks = arr.len() / N;
        let main_chunks = num_chunks - (num_chunks % 4);

        let mut offset = 0;
        let arr_ptr = arr.as_ptr();
        // SAFETY: main_chunks * N <= arr.len(), so each Simd::from_slice over an
        // N-wide window is in bounds.
        let mut i = 0;
        while i < main_chunks {
            let base = i * N;
            // SAFETY: base + 4*N <= arr.len() since i + 4 <= main_chunks.
            let c0 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base), N) };
            let c1 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + N), N) };
            let c2 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 2 * N), N) };
            let c3 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 3 * N), N) };

            let m0: Mask<_, N> = mask.get_simd(offset);
            let m1: Mask<_, N> = mask.get_simd(offset + N);
            let m2: Mask<_, N> = mask.get_simd(offset + 2 * N);
            let m3: Mask<_, N> = mask.get_simd(offset + 3 * N);

            state_0 = simd_f(state_0, m0.select(Simd::from_slice(c0), identity));
            state_1 = simd_f(state_1, m1.select(Simd::from_slice(c1), identity));
            state_2 = simd_f(state_2, m2.select(Simd::from_slice(c2), identity));
            state_3 = simd_f(state_3, m3.select(Simd::from_slice(c3), identity));

            offset += 4 * N;
            i += 4;
        }

        // Trailing 1-3 full chunks via existing single-accumulator path.
        let tail_start = main_chunks * N;
        let tail_full_end = num_chunks * N;
        let mut arr_chunks = arr[tail_start..].chunks_exact(N);
        for c in arr_chunks.by_ref().take(num_chunks - main_chunks) {
            let m: Mask<_, N> = mask.get_simd(offset);
            state_0 = simd_f(state_0, m.select(Simd::from_slice(c), identity));
            offset += N;
        }

        if arr.len() % N > 0 {
            let mut rest: [T; N] = identity.to_array();
            let arr_rest = &arr[tail_full_end..];
            rest[..arr_rest.len()].copy_from_slice(arr_rest);
            let m: Mask<_, N> = mask.get_simd(offset);
            state_0 = simd_f(state_0, m.select(Simd::from_array(rest), identity));
        }
    } else {
        let num_chunks = arr.len() / N;
        let main_chunks = num_chunks - (num_chunks % 4);

        let arr_ptr = arr.as_ptr();
        let mut i = 0;
        while i < main_chunks {
            let base = i * N;
            // SAFETY: base + 4*N <= arr.len() since i + 4 <= main_chunks.
            let c0 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base), N) };
            let c1 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + N), N) };
            let c2 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 2 * N), N) };
            let c3 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 3 * N), N) };

            state_0 = simd_f(state_0, Simd::from_slice(c0));
            state_1 = simd_f(state_1, Simd::from_slice(c1));
            state_2 = simd_f(state_2, Simd::from_slice(c2));
            state_3 = simd_f(state_3, Simd::from_slice(c3));

            i += 4;
        }

        // Trailing 1-3 full chunks.
        let tail_start = main_chunks * N;
        let tail_full_end = num_chunks * N;
        let mut arr_chunks = arr[tail_start..].chunks_exact(N);
        for c in arr_chunks.by_ref().take(num_chunks - main_chunks) {
            state_0 = simd_f(state_0, Simd::from_slice(c));
        }

        if arr.len() % N > 0 {
            let mut rest: [T; N] = identity.to_array();
            let arr_rest = &arr[tail_full_end..];
            rest[..arr_rest.len()].copy_from_slice(arr_rest);
            state_0 = simd_f(state_0, Simd::from_array(rest));
        }
    }

    // Final merge of the 4 parallel accumulators.
    let s01 = simd_f(state_0, state_1);
    let s23 = simd_f(state_2, state_3);
    Some(simd_f(s01, s23))
}

fn fold_agg_min_max_kernel<const N: usize, T, F>(
    arr: &[T],
    validity: Option<&Bitmap>,
    min_scalar_identity: T,
    max_scalar_identity: T,
    mut simd_f: F,
) -> Option<(Simd<T, N>, Simd<T, N>)>
where
    T: SimdElement + NativeType,
    F: FnMut((Simd<T, N>, Simd<T, N>), (Simd<T, N>, Simd<T, N>)) -> (Simd<T, N>, Simd<T, N>),
    LaneCount<N>: SupportedLaneCount,
{
    if arr.is_empty() {
        return None;
    }

    let min_identity = Simd::splat(min_scalar_identity);
    let max_identity = Simd::splat(max_scalar_identity);

    // 4 parallel (min, max) accumulators — widen ILP across the chunk loop.
    let mut state_0 = (min_identity, max_identity);
    let mut state_1 = (min_identity, max_identity);
    let mut state_2 = (min_identity, max_identity);
    let mut state_3 = (min_identity, max_identity);

    if let Some(valid) = validity {
        if valid.unset_bits() == arr.len() {
            return None;
        }

        let mask = BitMask::from_bitmap(valid);
        let num_chunks = arr.len() / N;
        let main_chunks = num_chunks - (num_chunks % 4);

        let mut offset = 0;
        let arr_ptr = arr.as_ptr();
        let mut i = 0;
        while i < main_chunks {
            let base = i * N;
            // SAFETY: base + 4*N <= arr.len() since i + 4 <= main_chunks.
            let c0 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base), N) };
            let c1 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + N), N) };
            let c2 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 2 * N), N) };
            let c3 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 3 * N), N) };

            let m0: Mask<_, N> = mask.get_simd(offset);
            let m1: Mask<_, N> = mask.get_simd(offset + N);
            let m2: Mask<_, N> = mask.get_simd(offset + 2 * N);
            let m3: Mask<_, N> = mask.get_simd(offset + 3 * N);

            let s0 = Simd::from_slice(c0);
            let s1 = Simd::from_slice(c1);
            let s2 = Simd::from_slice(c2);
            let s3 = Simd::from_slice(c3);

            state_0 = simd_f(
                state_0,
                (m0.select(s0, min_identity), m0.select(s0, max_identity)),
            );
            state_1 = simd_f(
                state_1,
                (m1.select(s1, min_identity), m1.select(s1, max_identity)),
            );
            state_2 = simd_f(
                state_2,
                (m2.select(s2, min_identity), m2.select(s2, max_identity)),
            );
            state_3 = simd_f(
                state_3,
                (m3.select(s3, min_identity), m3.select(s3, max_identity)),
            );

            offset += 4 * N;
            i += 4;
        }

        // Trailing 1-3 full chunks via state_0.
        let tail_start = main_chunks * N;
        let tail_full_end = num_chunks * N;
        let mut arr_chunks = arr[tail_start..].chunks_exact(N);
        for c in arr_chunks.by_ref().take(num_chunks - main_chunks) {
            let m: Mask<_, N> = mask.get_simd(offset);
            let slice = Simd::from_slice(c);
            state_0 = simd_f(
                state_0,
                (m.select(slice, min_identity), m.select(slice, max_identity)),
            );
            offset += N;
        }

        if arr.len() % N > 0 {
            let mut min_rest: [T; N] = min_identity.to_array();
            let mut max_rest: [T; N] = max_identity.to_array();

            let arr_rest = &arr[tail_full_end..];
            min_rest[..arr_rest.len()].copy_from_slice(arr_rest);
            max_rest[..arr_rest.len()].copy_from_slice(arr_rest);

            let m: Mask<_, N> = mask.get_simd(offset);

            let min_rest = Simd::from_array(min_rest);
            let max_rest = Simd::from_array(max_rest);

            state_0 = simd_f(
                state_0,
                (
                    m.select(min_rest, min_identity),
                    m.select(max_rest, max_identity),
                ),
            );
        }
    } else {
        let num_chunks = arr.len() / N;
        let main_chunks = num_chunks - (num_chunks % 4);

        let arr_ptr = arr.as_ptr();
        let mut i = 0;
        while i < main_chunks {
            let base = i * N;
            // SAFETY: base + 4*N <= arr.len() since i + 4 <= main_chunks.
            let c0 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base), N) };
            let c1 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + N), N) };
            let c2 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 2 * N), N) };
            let c3 = unsafe { std::slice::from_raw_parts(arr_ptr.add(base + 3 * N), N) };

            let s0 = Simd::from_slice(c0);
            let s1 = Simd::from_slice(c1);
            let s2 = Simd::from_slice(c2);
            let s3 = Simd::from_slice(c3);

            state_0 = simd_f(state_0, (s0, s0));
            state_1 = simd_f(state_1, (s1, s1));
            state_2 = simd_f(state_2, (s2, s2));
            state_3 = simd_f(state_3, (s3, s3));

            i += 4;
        }

        // Trailing 1-3 full chunks.
        let tail_start = main_chunks * N;
        let tail_full_end = num_chunks * N;
        let mut arr_chunks = arr[tail_start..].chunks_exact(N);
        for c in arr_chunks.by_ref().take(num_chunks - main_chunks) {
            let slice = Simd::from_slice(c);
            state_0 = simd_f(state_0, (slice, slice));
        }

        if arr.len() % N > 0 {
            let mut min_rest: [T; N] = min_identity.to_array();
            let mut max_rest: [T; N] = max_identity.to_array();

            let arr_rest = &arr[tail_full_end..];
            min_rest[..arr_rest.len()].copy_from_slice(arr_rest);
            max_rest[..arr_rest.len()].copy_from_slice(arr_rest);

            let min_rest = Simd::from_array(min_rest);
            let max_rest = Simd::from_array(max_rest);

            state_0 = simd_f(state_0, (min_rest, max_rest));
        }
    }

    // Final merge of the 4 parallel (min, max) accumulators.
    let s01 = simd_f(state_0, state_1);
    let s23 = simd_f(state_2, state_3);
    Some(simd_f(s01, s23))
}

macro_rules! impl_min_max_kernel_int {
    ($T:ty, $N:literal) => {
        impl MinMaxKernel for PrimitiveArray<$T> {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), self.validity(), <$T>::MAX, |a, b| {
                    a.simd_min(b)
                })
                .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), self.validity(), <$T>::MIN, |a, b| {
                    a.simd_max(b)
                })
                .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self.values(),
                    self.validity(),
                    <$T>::MAX,
                    <$T>::MIN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.min_ignore_nan_kernel()
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.max_ignore_nan_kernel()
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                self.min_max_ignore_nan_kernel()
            }
        }

        impl MinMaxKernel for [$T] {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::MAX, |a, b| a.simd_min(b))
                    .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::MIN, |a, b| a.simd_max(b))
                    .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self,
                    None,
                    <$T>::MAX,
                    <$T>::MIN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.min_ignore_nan_kernel()
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.max_ignore_nan_kernel()
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                self.min_max_ignore_nan_kernel()
            }
        }
    };
}

impl_min_max_kernel_int!(u8, 32);
impl_min_max_kernel_int!(u16, 16);
impl_min_max_kernel_int!(u32, 16);
impl_min_max_kernel_int!(u64, 8);
impl_min_max_kernel_int!(i8, 32);
impl_min_max_kernel_int!(i16, 16);
impl_min_max_kernel_int!(i32, 16);
impl_min_max_kernel_int!(i64, 8);

macro_rules! impl_min_max_kernel_float {
    ($T:ty, $N:literal) => {
        impl MinMaxKernel for PrimitiveArray<$T> {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), self.validity(), <$T>::NAN, |a, b| {
                    a.simd_min(b)
                })
                .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), self.validity(), <$T>::NAN, |a, b| {
                    a.simd_max(b)
                })
                .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self.values(),
                    self.validity(),
                    <$T>::NAN,
                    <$T>::NAN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(
                    self.values(),
                    self.validity(),
                    <$T>::INFINITY,
                    |a, b| (a.simd_lt(b) | a.simd_ne(a)).select(a, b),
                )
                .map(|s| scalar_reduce_min_propagate_nan(s.as_array()))
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(
                    self.values(),
                    self.validity(),
                    <$T>::NEG_INFINITY,
                    |a, b| (a.simd_gt(b) | a.simd_ne(a)).select(a, b),
                )
                .map(|s| scalar_reduce_max_propagate_nan(s.as_array()))
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self.values(),
                    self.validity(),
                    <$T>::INFINITY,
                    <$T>::NEG_INFINITY,
                    |(cmin, cmax), (min, max)| {
                        (
                            (cmin.simd_lt(min) | cmin.simd_ne(cmin)).select(cmin, min),
                            (cmax.simd_gt(max) | cmax.simd_ne(cmax)).select(cmax, max),
                        )
                    },
                )
                .map(|(min, max)| {
                    (
                        scalar_reduce_min_propagate_nan(min.as_array()),
                        scalar_reduce_max_propagate_nan(max.as_array()),
                    )
                })
            }
        }

        impl MinMaxKernel for [$T] {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::NAN, |a, b| a.simd_min(b))
                    .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::NAN, |a, b| a.simd_max(b))
                    .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self,
                    None,
                    <$T>::NAN,
                    <$T>::NAN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::INFINITY, |a, b| {
                    (a.simd_lt(b) | a.simd_ne(a)).select(a, b)
                })
                .map(|s| scalar_reduce_min_propagate_nan(s.as_array()))
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::NEG_INFINITY, |a, b| {
                    (a.simd_gt(b) | a.simd_ne(a)).select(a, b)
                })
                .map(|s| scalar_reduce_max_propagate_nan(s.as_array()))
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self,
                    None,
                    <$T>::INFINITY,
                    <$T>::NEG_INFINITY,
                    |(cmin, cmax), (min, max)| {
                        (
                            (cmin.simd_lt(min) | cmin.simd_ne(cmin)).select(cmin, min),
                            (cmax.simd_gt(max) | cmax.simd_ne(cmax)).select(cmax, max),
                        )
                    },
                )
                .map(|(min, max)| {
                    (
                        scalar_reduce_min_propagate_nan(min.as_array()),
                        scalar_reduce_max_propagate_nan(max.as_array()),
                    )
                })
            }
        }
    };
}

impl_min_max_kernel_float!(f32, 16);
impl_min_max_kernel_float!(f64, 8);
