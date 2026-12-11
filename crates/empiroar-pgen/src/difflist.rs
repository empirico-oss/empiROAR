//! The PGEN difflist: a sparse list of (sample ID, hard call) pairs.
//!
//! Every compressed main-track encoding is built out of this. A rare variant
//! stores only the samples that are not hom-REF; an LD-compressed record stores
//! only the samples whose call differs from its base. The construct is
//! deliberately not a plain delta list: sample IDs are grouped in 64s with each
//! group's leader stored absolutely and its byte size recorded, so a reader can
//! skip to a group without decoding the ones before it.
//!
//! # The two bytes that are easy to get wrong
//!
//! The group-size component stores each group's byte size **minus 63**, because
//! the smallest a 63-delta group can be is 63 bytes and the largest exceeds 255.
//! Forgetting the bias makes every group after the first start in the wrong
//! place. And the size of the **last** group is not stored at all, which is why
//! the component is `G - 1` bytes rather than `G`.
//!
//! The other trap is that there is no delta for a group leader: the deltas
//! number `L - G`, not `L - 1`. A parser that expected `L - 1` would read one
//! varint too many per group and then interpret genotype bytes as sample IDs.

use crate::error::{PgenError, PgenResult};
use crate::spec::{difflist_id_bytes, packed_2bit_bytes, read_varint, varint_len, write_varint};
use crate::HardCallCategory;

/// Entries per group. Fixed by the specification.
const GROUP_LEN: usize = 64;

/// Bias subtracted from every stored group byte size.
const GROUP_SIZE_BIAS: usize = 63;

/// Write a difflist, the exact inverse of [`walk_difflist`].
///
/// `ids` must be strictly ascending sample indices and `codes[i]` the PGEN
/// two-bit code for `ids[i]`. Both are borrowed from buffers the caller reuses
/// across variants, and `out` is appended to rather than returned, so a
/// whole-genome export allocates nothing per row.
///
/// # The two components that need care
///
/// The group size table is written *before* the deltas whose length it
/// describes, so those bytes are reserved and patched once each group is
/// encoded. Writing the groups to a side buffer first and concatenating would
/// be simpler to read and would allocate per group per variant.
///
/// A full group's deltas cannot overflow the biased single byte, and it is
/// worth knowing why rather than trusting it: a group holds at most 63 deltas,
/// each a varint over a `u32` and so at most five bytes, giving 315 against the
/// 318 the field can express. The debug assertion below pins that.
pub(crate) fn write_difflist(ids: &[u32], codes: &[u8], sample_count: u32, out: &mut Vec<u8>) {
    debug_assert_eq!(ids.len(), codes.len());
    write_varint(out, ids.len() as u64);
    if ids.is_empty() {
        return;
    }
    debug_assert!(
        ids.windows(2).all(|w| w[0] < w[1]),
        "difflist entries must be strictly ascending"
    );

    let groups = ids.len().div_ceil(GROUP_LEN);
    let id_bytes = difflist_id_bytes(sample_count);

    for group in 0..groups {
        out.extend_from_slice(&ids[group * GROUP_LEN].to_le_bytes()[..id_bytes]);
    }

    // Reserved now, patched once each group's deltas are written. The size of
    // the last group is not stored, which is why this is `groups - 1` wide.
    let sizes_at = out.len();
    out.resize(sizes_at + groups - 1, 0);

    let categories_at = out.len();
    out.resize(categories_at + packed_2bit_bytes(codes.len()), 0);
    for (index, code) in codes.iter().enumerate() {
        out[categories_at + index / 4] |= code << ((index % 4) * 2);
    }

    for group in 0..groups {
        let start = group * GROUP_LEN;
        let end = (start + GROUP_LEN).min(ids.len());
        let group_deltas_at = out.len();
        for index in start + 1..end {
            write_varint(out, u64::from(ids[index] - ids[index - 1]));
        }
        if group + 1 < groups {
            let size = out.len() - group_deltas_at;
            debug_assert!(
                (GROUP_SIZE_BIAS..=GROUP_SIZE_BIAS + 255).contains(&size),
                "a full group's delta bytes must fit the biased single-byte size field"
            );
            out[sizes_at + group] = (size - GROUP_SIZE_BIAS) as u8;
        }
    }
}

/// The fewest bytes a difflist of `length` entries could occupy.
///
/// Every component but the deltas has a size fixed by the entry count, and each
/// non-leader delta is at least one byte, so this is exact except for how far
/// apart the sample indices happen to be. The chooser uses it to discard a
/// candidate without building its entry list, which is what keeps the common
/// case at one cardinality query per candidate rather than a pass over the
/// cohort.
pub(crate) fn difflist_lower_bound(length: usize, sample_count: u32) -> usize {
    if length == 0 {
        return varint_len(0);
    }
    let groups = length.div_ceil(GROUP_LEN);
    varint_len(length as u64)
        + groups * difflist_id_bytes(sample_count)
        + (groups - 1)
        + packed_2bit_bytes(length)
        + (length - groups)
}

/// Walk a difflist of (sample ID, hard call) pairs, returning the bytes it
/// occupied.
///
/// `visit` is called once per entry in ascending sample order. Passing a
/// closure rather than returning a `Vec` keeps a whole-genome ingest from
/// allocating per variant: the caller writes straight into the buffer it
/// already owns.
///
/// `decode_code` turns a stored two-bit value into a category, because a
/// storage-mode `0x01` file numbers them differently from every other mode and
/// this module has no business knowing which it is reading.
pub fn walk_difflist(
    body: &[u8],
    at: usize,
    sample_count: u32,
    decode_code: fn(u8) -> HardCallCategory,
    mut visit: impl FnMut(u32, HardCallCategory) -> PgenResult<()>,
) -> PgenResult<usize> {
    let (length, mut cursor) = read_varint(body, at)?;
    let length = usize::try_from(length)
        .map_err(|_| PgenError::malformed("a difflist claims more entries than fit in memory"))?;
    if length == 0 {
        return Ok(cursor);
    }
    if length > sample_count as usize {
        return Err(PgenError::malformed(format!(
            "a difflist claims {length} entries but the cohort has only {sample_count} sample(s)"
        )));
    }

    let groups = length.div_ceil(GROUP_LEN);
    let id_bytes = difflist_id_bytes(sample_count);

    let leaders_at = at + cursor;
    cursor += groups * id_bytes;
    let sizes_at = at + cursor;
    cursor += groups - 1;
    let categories_at = at + cursor;
    cursor += packed_2bit_bytes(length);
    let deltas_at = at + cursor;

    if body.len() < deltas_at {
        return Err(PgenError::truncated(
            "a difflist's fixed-width components",
            format!(
                "the record body is {} bytes but the list needs at least {deltas_at}",
                body.len()
            ),
        ));
    }

    let mut delta_cursor = deltas_at;
    for group in 0..groups {
        let group_start = group * GROUP_LEN;
        let in_group = (length - group_start).min(GROUP_LEN);

        let mut sample = read_leader(body, leaders_at + group * id_bytes, id_bytes)?;
        let group_deltas_at = delta_cursor;

        for entry in group_start..group_start + in_group {
            if entry != group_start {
                let (delta, used) = read_varint(body, delta_cursor)?;
                delta_cursor += used;
                sample = sample
                    .checked_add(u32::try_from(delta).map_err(|_| {
                        PgenError::malformed("a difflist delta does not fit in a sample index")
                    })?)
                    .ok_or_else(|| {
                        PgenError::malformed("a difflist's sample IDs overflow past the cohort")
                    })?;
            }
            if sample >= sample_count {
                return Err(PgenError::malformed(format!(
                    "a difflist names sample #{sample} but the cohort has {sample_count}; the \
                     list is corrupt or was written for a different .psam"
                )));
            }
            let code = read_packed_code(body, categories_at, entry)?;
            visit(sample, decode_code(code))?;
        }

        // Every group but the last records its own byte size, biased by 63.
        // Checking it costs one comparison per 64 entries and turns a
        // desynchronised parse — which otherwise reads genotype bytes as
        // sample IDs and produces plausible nonsense — into an error.
        if group + 1 < groups {
            let stated = usize::from(*body.get(sizes_at + group).ok_or_else(|| {
                PgenError::truncated(
                    "a difflist's group size table",
                    format!("no byte at offset {}", sizes_at + group),
                )
            })?) + GROUP_SIZE_BIAS;
            let actual = delta_cursor - group_deltas_at;
            if stated != actual {
                return Err(PgenError::malformed(format!(
                    "difflist group {group} declares {stated} delta byte(s) but its varints \
                     occupy {actual}; the list is corrupt"
                )));
            }
        }
    }

    Ok(delta_cursor - at)
}

fn read_leader(body: &[u8], at: usize, id_bytes: usize) -> PgenResult<u32> {
    let slice = body.get(at..at + id_bytes).ok_or_else(|| {
        PgenError::truncated(
            "a difflist group leader",
            format!("no {id_bytes} bytes at offset {at}"),
        )
    })?;
    let mut value = 0u32;
    for (shift, byte) in slice.iter().enumerate() {
        value |= u32::from(*byte) << (8 * shift);
    }
    Ok(value)
}

fn read_packed_code(body: &[u8], at: usize, index: usize) -> PgenResult<u8> {
    let byte = *body.get(at + index / 4).ok_or_else(|| {
        PgenError::truncated(
            "a difflist's packed genotype categories",
            format!("no byte at offset {}", at + index / 4),
        )
    })?;
    Ok((byte >> ((index % 4) * 2)) & 0b11)
}
