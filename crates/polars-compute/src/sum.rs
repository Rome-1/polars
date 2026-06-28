use std::ops::Add;
#[cfg(feature = "simd")]
use std::simd::prelude::*;

use arrow::array::{Array, PrimitiveArray};
use arrow::bitmap::bitmask::BitMask;
use arrow::types::NativeType;
use num_traits::Zero;

macro_rules! wrapping_impl {
    ($trait_name:ident, $method:ident, $t:ty) => {
        impl $trait_name for $t {
            #[inline(always)]
            fn wrapping_add(&self, v: &Self) -> Self {
                <$t>::$method(*self, *v)
            }
        }
    };
}

/// Performs addition that wraps around on overflow.
///
/// Differs from num::WrappingAdd in that this is also implemented for floats.
pub trait WrappingAdd: Sized {
    /// Wrapping (modular) addition. Computes `self + other`, wrapping around at
    /// the boundary of the type.
    fn wrapping_add(&self, v: &Self) -> Self;
}

wrapping_impl!(WrappingAdd, wrapping_add, u8);
wrapping_impl!(WrappingAdd, wrapping_add, u16);
wrapping_impl!(WrappingAdd, wrapping_add, u32);
wrapping_impl!(WrappingAdd, wrapping_add, u64);
wrapping_impl!(WrappingAdd, wrapping_add, usize);
wrapping_impl!(WrappingAdd, wrapping_add, u128);

wrapping_impl!(WrappingAdd, wrapping_add, i8);
wrapping_impl!(WrappingAdd, wrapping_add, i16);
wrapping_impl!(WrappingAdd, wrapping_add, i32);
wrapping_impl!(WrappingAdd, wrapping_add, i64);
wrapping_impl!(WrappingAdd, wrapping_add, isize);
wrapping_impl!(WrappingAdd, wrapping_add, i128);

wrapping_impl!(WrappingAdd, add, f32);
wrapping_impl!(WrappingAdd, add, f64);

#[cfg(feature = "simd")]
const STRIPE: usize = 16;

fn wrapping_sum_with_mask_scalar<T: Zero + WrappingAdd + Copy>(vals: &[T], mask: &BitMask) -> T {
    assert!(vals.len() == mask.len());
    vals.iter()
        .enumerate()
        .map(|(i, x)| {
            // No filter but rather select of 0 for cmov opt.
            if mask.get(i) {
                *x
            } else {
                T::zero()
            }
        })
        .fold(T::zero(), |a, b| a.wrapping_add(&b))
}

#[cfg(not(feature = "simd"))]
impl<T> WrappingSum for T
where
    T: NativeType + WrappingAdd + Zero,
{
    fn wrapping_sum(vals: &[Self]) -> Self {
        vals.iter()
            .copied()
            .fold(T::zero(), |a, b| a.wrapping_add(&b))
    }

    fn wrapping_sum_with_validity(vals: &[Self], mask: &BitMask) -> Self {
        wrapping_sum_with_mask_scalar(vals, mask)
    }
}

#[cfg(feature = "simd")]
impl<T> WrappingSum for T
where
    T: NativeType + WrappingAdd + Zero + crate::SimdPrimitive,
{
    fn wrapping_sum(vals: &[Self]) -> Self {
        // 4-way scalar unroll: 4 independent accumulators break the latency
        // dependency chain of a single-accumulator fold, letting the backend
        // schedule wrapping-adds in parallel and (in some target features)
        // auto-vectorize the inner loop.
        let mut a0 = T::zero();
        let mut a1 = T::zero();
        let mut a2 = T::zero();
        let mut a3 = T::zero();
        let chunks = vals.chunks_exact(4);
        let remainder = chunks.remainder();
        for c in chunks {
            a0 = a0.wrapping_add(&c[0]);
            a1 = a1.wrapping_add(&c[1]);
            a2 = a2.wrapping_add(&c[2]);
            a3 = a3.wrapping_add(&c[3]);
        }
        let mut tail = T::zero();
        for v in remainder {
            tail = tail.wrapping_add(v);
        }
        let p01 = a0.wrapping_add(&a1);
        let p23 = a2.wrapping_add(&a3);
        p01.wrapping_add(&p23).wrapping_add(&tail)
    }

    fn wrapping_sum_with_validity(vals: &[Self], mask: &BitMask) -> Self {
        assert!(vals.len() == mask.len());
        let remainder = vals.len() % STRIPE;
        let (rest, main) = vals.split_at(remainder);
        let (rest_mask, main_mask) = mask.split_at(remainder);
        let zero: Simd<T, STRIPE> = Simd::default();

        // Per-iteration lane-wise add helper. Keeps semantics identical to the
        // scalar `WrappingAdd` impl (wrapping for ints, plain add for floats)
        // by round-tripping through arrays. The compiler specialises per T.
        #[inline(always)]
        fn lane_wrapping_add<U>(a: Simd<U, STRIPE>, b: Simd<U, STRIPE>) -> Simd<U, STRIPE>
        where
            U: NativeType + WrappingAdd + crate::SimdPrimitive,
        {
            let a = a.to_array();
            let b = b.to_array();
            Simd::from_array(std::array::from_fn(|i| a[i].wrapping_add(&b[i])))
        }

        // Codex-refine: pick the unroll factor based on per-iter byte footprint.
        // 4-way only when STRIPE * size_of::<T> * 4 <= 256 bytes; else 2-way; else 1-way.
        // size_of::<T>() is const-folded per monomorphization so the dead branches
        // are eliminated by the optimizer.
        let bytes_per_vec = STRIPE * std::mem::size_of::<T>();
        let acc: usize = if bytes_per_vec * 4 <= 256 {
            4
        } else if bytes_per_vec * 2 <= 256 {
            2
        } else {
            1
        };

        let mut iter = main.chunks_exact(STRIPE).enumerate();
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;

        if acc == 4 {
            // 4-way unrolled: 4 independent accumulators consume 4 STRIPE chunks/iter.
            loop {
                let Some((i0, c0)) = iter.next() else { break };
                let Some((i1, c1)) = iter.next() else {
                    let m0: Mask<_, STRIPE> = main_mask.get_simd(i0 * STRIPE);
                    acc0 = lane_wrapping_add(acc0, m0.select(Simd::from_slice(c0), zero));
                    break;
                };
                let Some((i2, c2)) = iter.next() else {
                    let m0: Mask<_, STRIPE> = main_mask.get_simd(i0 * STRIPE);
                    let m1: Mask<_, STRIPE> = main_mask.get_simd(i1 * STRIPE);
                    acc0 = lane_wrapping_add(acc0, m0.select(Simd::from_slice(c0), zero));
                    acc1 = lane_wrapping_add(acc1, m1.select(Simd::from_slice(c1), zero));
                    break;
                };
                let Some((i3, c3)) = iter.next() else {
                    let m0: Mask<_, STRIPE> = main_mask.get_simd(i0 * STRIPE);
                    let m1: Mask<_, STRIPE> = main_mask.get_simd(i1 * STRIPE);
                    let m2: Mask<_, STRIPE> = main_mask.get_simd(i2 * STRIPE);
                    acc0 = lane_wrapping_add(acc0, m0.select(Simd::from_slice(c0), zero));
                    acc1 = lane_wrapping_add(acc1, m1.select(Simd::from_slice(c1), zero));
                    acc2 = lane_wrapping_add(acc2, m2.select(Simd::from_slice(c2), zero));
                    break;
                };
                let m0: Mask<_, STRIPE> = main_mask.get_simd(i0 * STRIPE);
                let m1: Mask<_, STRIPE> = main_mask.get_simd(i1 * STRIPE);
                let m2: Mask<_, STRIPE> = main_mask.get_simd(i2 * STRIPE);
                let m3: Mask<_, STRIPE> = main_mask.get_simd(i3 * STRIPE);
                acc0 = lane_wrapping_add(acc0, m0.select(Simd::from_slice(c0), zero));
                acc1 = lane_wrapping_add(acc1, m1.select(Simd::from_slice(c1), zero));
                acc2 = lane_wrapping_add(acc2, m2.select(Simd::from_slice(c2), zero));
                acc3 = lane_wrapping_add(acc3, m3.select(Simd::from_slice(c3), zero));
            }
        } else if acc == 2 {
            // 2-way unrolled: 2 independent accumulators (used for wider T like u64/i64/f64).
            loop {
                let Some((i0, c0)) = iter.next() else { break };
                let Some((i1, c1)) = iter.next() else {
                    let m0: Mask<_, STRIPE> = main_mask.get_simd(i0 * STRIPE);
                    acc0 = lane_wrapping_add(acc0, m0.select(Simd::from_slice(c0), zero));
                    break;
                };
                let m0: Mask<_, STRIPE> = main_mask.get_simd(i0 * STRIPE);
                let m1: Mask<_, STRIPE> = main_mask.get_simd(i1 * STRIPE);
                acc0 = lane_wrapping_add(acc0, m0.select(Simd::from_slice(c0), zero));
                acc1 = lane_wrapping_add(acc1, m1.select(Simd::from_slice(c1), zero));
            }
        } else {
            // 1-way fallback (preserves original behaviour for extra-wide T).
            for (i, a) in iter {
                let m: Mask<_, STRIPE> = main_mask.get_simd(i * STRIPE);
                acc0 = lane_wrapping_add(acc0, m.select(Simd::from_slice(a), zero));
            }
        }

        // Horizontal reduce: combine the (up to 4) accumulator vectors lane-wise,
        // then reduce the resulting vector to a scalar.
        let combined01 = lane_wrapping_add(acc0, acc1);
        let combined23 = lane_wrapping_add(acc2, acc3);
        let vsum = lane_wrapping_add(combined01, combined23);

        let mainsum = vsum
            .to_array()
            .into_iter()
            .fold(T::zero(), |a, b| a.wrapping_add(&b));

        // TODO: faster remainder.
        let restsum = wrapping_sum_with_mask_scalar(rest, &rest_mask);
        mainsum.wrapping_add(&restsum)
    }
}

#[cfg(feature = "simd")]
impl WrappingSum for u128 {
    fn wrapping_sum(vals: &[Self]) -> Self {
        vals.iter().copied().fold(0, |a, b| a.wrapping_add(b))
    }

    fn wrapping_sum_with_validity(vals: &[Self], mask: &BitMask) -> Self {
        wrapping_sum_with_mask_scalar(vals, mask)
    }
}

#[cfg(feature = "simd")]
impl WrappingSum for i128 {
    fn wrapping_sum(vals: &[Self]) -> Self {
        vals.iter().copied().fold(0, |a, b| a.wrapping_add(b))
    }

    fn wrapping_sum_with_validity(vals: &[Self], mask: &BitMask) -> Self {
        wrapping_sum_with_mask_scalar(vals, mask)
    }
}

pub trait WrappingSum: Sized {
    fn wrapping_sum(vals: &[Self]) -> Self;
    fn wrapping_sum_with_validity(vals: &[Self], mask: &BitMask) -> Self;
}

pub fn wrapping_sum_arr<T>(arr: &PrimitiveArray<T>) -> T
where
    T: NativeType + WrappingSum,
{
    let validity = arr.validity().filter(|_| arr.null_count() > 0);
    if let Some(mask) = validity {
        WrappingSum::wrapping_sum_with_validity(arr.values(), &BitMask::from_bitmap(mask))
    } else {
        WrappingSum::wrapping_sum(arr.values())
    }
}
