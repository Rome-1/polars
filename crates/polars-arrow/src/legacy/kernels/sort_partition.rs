use std::fmt::Debug;

use polars_utils::IdxSize;

use crate::types::NativeType;

/// Width of the chunked equality-boundary scan. Picked to map cleanly to a
/// 128-bit SIMD lane (e.g. 16x i8, 8x i16, 4x i32, 2x i64) so the body
/// auto-vectorizes on the integer/date/time physical types where `tot_ne` is
/// just `!=`. Float NaN semantics are *not* preserved by this fast path —
/// callers must invoke this only on types where `tot_ne` == `!=`.
const SCAN_CHUNK: usize = 16;

/// Locate the first index `i` in `values` where `values[i] != prev`, treating
/// `prev` as the comparison anchor for the *first* element only (subsequent
/// elements compare against `values[i-1]`). Returns `values.len()` if no
/// boundary is found.
///
/// SAFETY/SEMANTICS: For sorted input the result is identical to the scalar
/// scan `while values[i] == first { i += 1; }` because in a sorted run
/// `values[i] == values[i-1]` iff `values[i] == first` (the run anchor).
///
/// Only safe to call on `T` where `tot_ne` is bit-identical to `!=`. For the
/// integer/date/time physical types this is true (see polars-utils
/// `impl_trivial_total!` macro). Float types have NaN-aware `tot_ne` and
/// must use the scalar fallback path.
#[inline]
fn next_boundary<T>(values: &[T], prev: &T) -> usize
where
    T: NativeType,
{
    let len = values.len();
    if len == 0 {
        return 0;
    }
    // Fast path: bail out immediately if the first element already differs.
    if values[0].tot_ne(prev) {
        return 0;
    }
    let mut i = 1usize;
    // Chunked scan over the bulk of the slice. Compare each element with its
    // predecessor; the compiler will fold the chunk body into SIMD lanes on
    // primitive integers/dates/times because `tot_ne` is `#[inline(always)]`
    // `!=` for those types.
    while i + SCAN_CHUNK <= len {
        let chunk = &values[i..i + SCAN_CHUNK];
        let prev_chunk = &values[i - 1..i - 1 + SCAN_CHUNK];
        // Compute per-lane inequality mask without branching inside the loop.
        let mut mask: u32 = 0;
        for k in 0..SCAN_CHUNK {
            mask |= (chunk[k].tot_ne(&prev_chunk[k]) as u32) << k;
        }
        if mask != 0 {
            return i + (mask.trailing_zeros() as usize);
        }
        i += SCAN_CHUNK;
    }
    // Scalar tail.
    while i < len {
        if values[i].tot_ne(&values[i - 1]) {
            return i;
        }
        i += 1;
    }
    len
}

/// Find partition indexes such that every partition contains unique groups.
fn find_partition_points<T>(values: &[T], n: usize, descending: bool) -> Vec<usize>
where
    T: Debug + NativeType,
{
    let len = values.len();
    if n > len {
        return find_partition_points(values, len / 2, descending);
    }
    if n < 2 {
        return vec![];
    }
    let chunk_size = len / n;

    let mut partition_points = Vec::with_capacity(n + 1);

    let mut start_idx = 0;
    loop {
        let end_idx = start_idx + chunk_size;
        if end_idx >= len {
            break;
        }
        // first take that partition as a slice
        // and then find the location where the group of the latest value starts
        let part = &values[start_idx..end_idx];

        let latest_val = values[end_idx];
        let idx = if descending {
            part.partition_point(|v| v.tot_gt(&latest_val))
        } else {
            part.partition_point(|v| v.tot_lt(&latest_val))
        };

        if idx != 0 {
            partition_points.push(idx + start_idx)
        }

        start_idx += chunk_size;
    }
    partition_points
}

pub fn create_clean_partitions<T>(values: &[T], n: usize, descending: bool) -> Vec<&[T]>
where
    T: Debug + NativeType,
{
    let part_idx = find_partition_points(values, n, descending);
    let mut out = Vec::with_capacity(n + 1);

    let mut start_idx = 0_usize;
    for end_idx in part_idx {
        if end_idx != start_idx {
            out.push(&values[start_idx..end_idx]);
            start_idx = end_idx;
        }
    }
    let latest = &values[start_idx..];
    if !latest.is_empty() {
        out.push(latest)
    }

    out
}

pub fn partition_to_groups_amortized<T>(
    values: &[T],
    first_group_offset: IdxSize,
    nulls_first: bool,
    offset: IdxSize,
    out: &mut Vec<[IdxSize; 2]>,
) where
    T: Debug + NativeType,
{
    if !values.is_empty() {
        out.clear();
        if nulls_first && first_group_offset > 0 {
            out.push([0, first_group_offset])
        }

        let mut first_idx = if nulls_first { first_group_offset } else { 0 } + offset;

        // Chunked boundary scan: in a sorted slice every group boundary occurs
        // where adjacent elements differ. Walk run-by-run rather than
        // element-by-element so the inner equality scan can auto-vectorize on
        // integer/date/time physical types (where `tot_ne` lowers to `!=`).
        // Float NaN semantics are preserved because `next_boundary` invokes
        // the same `tot_ne` trait method as the original scalar loop.
        let len_total = values.len();
        let mut anchor: usize = 0; // index of the current run's first element
        loop {
            let suffix = &values[anchor..];
            if suffix.len() <= 1 {
                break;
            }
            // `next_boundary` returns the offset of the first element in
            // `suffix[1..]` that differs from `suffix[0]`. Add 1 to convert
            // back to an offset within `suffix`, then to an absolute index.
            let anchor_val = &suffix[0];
            let rel = next_boundary(&suffix[1..], anchor_val);
            let next_anchor = anchor + 1 + rel;
            if next_anchor >= len_total {
                break;
            }
            let run_len = (next_anchor - anchor) as IdxSize;
            out.push([first_idx, run_len]);
            first_idx += run_len;
            anchor = next_anchor;
        }
        // add last group
        if nulls_first {
            out.push([
                first_idx,
                values.len() as IdxSize + first_group_offset - first_idx,
            ]);
        } else {
            out.push([first_idx, values.len() as IdxSize - (first_idx - offset)]);
        }

        if !nulls_first && first_group_offset > 0 {
            out.push([values.len() as IdxSize + offset, first_group_offset])
        }
    }
}

/// Take a clean-partitioned slice and return the groups slices
/// With clean-partitioned we mean that the slice contains all groups and are not spilled to another partition.
///
/// `first_group_offset` can be used to add insert the `null` values group.
pub fn partition_to_groups<T>(
    values: &[T],
    first_group_offset: IdxSize,
    nulls_first: bool,
    offset: IdxSize,
) -> Vec<[IdxSize; 2]>
where
    T: Debug + NativeType,
{
    if values.is_empty() {
        return vec![];
    }
    let mut out = Vec::with_capacity(values.len() / 10);
    partition_to_groups_amortized(values, first_group_offset, nulls_first, offset, &mut out);
    out
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_partition_points() {
        let values = &[1, 3, 3, 3, 3, 5, 5, 5, 9, 9, 10];

        assert_eq!(find_partition_points(values, 4, false), &[1, 5, 8, 10]);
        assert_eq!(
            partition_to_groups(values, 0, true, 0),
            &[[0, 1], [1, 4], [5, 3], [8, 2], [10, 1]]
        );
        assert_eq!(
            partition_to_groups(values, 5, true, 0),
            &[[0, 5], [5, 1], [6, 4], [10, 3], [13, 2], [15, 1]]
        );
        assert_eq!(
            partition_to_groups(values, 5, false, 0),
            &[[0, 1], [1, 4], [5, 3], [8, 2], [10, 1], [11, 5]]
        );
    }
}
