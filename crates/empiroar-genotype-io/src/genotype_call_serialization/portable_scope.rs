//! Copy the CRoaring portable containers a [`ContainerScope`] names.
//!
//! The on-disk genotype cell is three portable bitmaps with a 12-byte length
//! prefix. Each bitmap is the CRoaring portable format (`ra_portable_serialize`):
//!
//! No-run cookie `12346` (`SERIAL_COOKIE_NO_RUNCONTAINER`):
//!
//! ```text
//! cookie: u32
//! size: u32                 container count
//! (key: u16, card-1: u16) × size
//! offsets: u32 × size       byte offset of each container from the buffer start
//! containers...
//! ```
//!
//! Run cookie `12347` (`SERIAL_COOKIE`), little-endian on every platform:
//!
//! ```text
//! cookie: u16 = 12347
//! size-1: u16
//! run bitmap: ceil(size / 8) bytes    bit i set means container i is a run
//! (key: u16, card-1: u16) × size
//! [offsets: u32 × size]               present when size >= 4; offsets from buffer start
//! containers...
//! ```
//!
//! A container is an array of `u16` (cardinality ≤ 4096), an 8 KiB bitmap, or a
//! run container of `(start: u16, length: u16)` pairs. The stored cardinality
//! field is always `cardinality - 1`, including for run containers.

use std::cell::RefCell;

use croaring::{Bitmap, Portable};

use crate::container_scope::ContainerScope;

const COOKIE_NO_RUN: u32 = 12346;
const COOKIE_RUN: u16 = 12347;
const NO_OFFSET_THRESHOLD: u32 = 4;
const ARRAY_CARD_LIMIT: u32 = 4096;
const BITMAP_CONTAINER_BYTES: usize = 8192;

thread_local! {
    /// Portable bytes of the in-scope containers. One buffer per worker so a
    /// batch decode does not allocate a fresh `Vec` per bitmap.
    static SCOPED_PORTABLE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// One portable bitmap after a scoped decode, plus the containers it touched.
#[derive(Debug, Clone)]
pub struct ScopedBitmap {
    pub bitmap: Bitmap,
    /// Length of the source portable buffer, including containers the scope
    /// skipped. `containers_skipped` is the skip signal; this field stays the
    /// cell size so a scoped run and a full run of the same cell compare.
    pub payload_bytes: usize,
    pub containers_decoded: usize,
    pub containers_skipped: usize,
}

/// Deserialize one portable bitmap, keeping only containers whose key is in
/// `scope`. A full scope, or a bitmap whose every key is already in scope,
/// calls `try_deserialize` on the original bytes.
///
/// Returns `None` on a truncated or inconsistent header, matching
/// [`Bitmap::try_deserialize`].
pub fn deserialize_scoped(data: &[u8], scope: &ContainerScope) -> Option<ScopedBitmap> {
    if scope.is_full() {
        let bitmap = Bitmap::try_deserialize::<Portable>(data)?;
        let n = PortableHeader::parse(data)
            .map(|header| header.n_containers as usize)
            .unwrap_or(0);
        return Some(ScopedBitmap {
            bitmap,
            payload_bytes: data.len(),
            containers_decoded: n,
            containers_skipped: 0,
        });
    }
    let header = PortableHeader::parse(data)?;
    let n = header.n_containers as usize;
    let kept = header
        .keys(data)
        .filter(|key| scope.contains_key(*key))
        .count();
    let bitmap = if kept == n {
        Bitmap::try_deserialize::<Portable>(data)?
    } else {
        SCOPED_PORTABLE.with(|cell| {
            let mut buffer = cell.borrow_mut();
            buffer.clear();
            copy_scoped_portable_with_header(data, &header, scope, &mut buffer)?;
            Bitmap::try_deserialize::<Portable>(buffer.as_slice())
        })?
    };
    Some(ScopedBitmap {
        bitmap,
        payload_bytes: data.len(),
        containers_decoded: kept,
        containers_skipped: n - kept,
    })
}

struct PortableHeader {
    has_run: bool,
    n_containers: u32,
    run_bitmap_offset: usize,
    run_bitmap_len: usize,
    pairs_offset: usize,
    offsets_offset: Option<usize>,
    containers_offset: usize,
}

impl PortableHeader {
    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 4 {
            return None;
        }
        let cookie_word = read_u32(data, 0)?;
        let (has_run, n_containers, after_cookie) = if cookie_word == COOKIE_NO_RUN {
            if data.len() < 8 {
                return None;
            }
            let n = read_u32(data, 4)?;
            (false, n, 8usize)
        } else if (cookie_word & 0xFFFF) as u16 == COOKIE_RUN {
            let n = (cookie_word >> 16) + 1;
            (true, n, 4usize)
        } else {
            return None;
        };
        if n_containers > (1 << 16) {
            return None;
        }
        let n = n_containers as usize;
        let run_bitmap_len = if has_run { n.div_ceil(8) } else { 0 };
        let pairs_offset = after_cookie + run_bitmap_len;
        let after_pairs = pairs_offset + n * 4;
        let (offsets_offset, containers_offset) = if !has_run || n_containers >= NO_OFFSET_THRESHOLD
        {
            (Some(after_pairs), after_pairs + n * 4)
        } else {
            (None, after_pairs)
        };
        if data.len() < containers_offset {
            return None;
        }
        Some(Self {
            has_run,
            n_containers,
            run_bitmap_offset: after_cookie,
            run_bitmap_len,
            pairs_offset,
            offsets_offset,
            containers_offset,
        })
    }

    fn keys<'a>(&self, data: &'a [u8]) -> impl Iterator<Item = u16> + 'a {
        let start = self.pairs_offset;
        let n = self.n_containers as usize;
        (0..n).filter_map(move |i| read_u16(data, start + i * 4))
    }

    fn key(&self, data: &[u8], index: usize) -> Option<u16> {
        read_u16(data, self.pairs_offset + index * 4)
    }

    fn card_minus_one(&self, data: &[u8], index: usize) -> Option<u16> {
        read_u16(data, self.pairs_offset + index * 4 + 2)
    }

    fn is_run(&self, data: &[u8], index: usize) -> bool {
        if !self.has_run || index / 8 >= self.run_bitmap_len {
            return false;
        }
        let byte = data[self.run_bitmap_offset + index / 8];
        (byte & (1u8 << (index % 8))) != 0
    }
}

/// Rewrite `data` into `out`, dropping containers whose key is outside `scope`.
fn copy_scoped_portable_with_header(
    data: &[u8],
    header: &PortableHeader,
    scope: &ContainerScope,
    out: &mut Vec<u8>,
) -> Option<()> {
    let n = header.n_containers as usize;
    let mut kept: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        let key = header.key(data, i)?;
        if scope.contains_key(key) {
            kept.push(i);
        }
    }
    let kept_n = kept.len() as u32;
    let any_kept_run = header.has_run && kept.iter().any(|&i| header.is_run(data, i));

    if any_kept_run {
        let cookie = COOKIE_RUN as u32 | ((kept_n.saturating_sub(1)) << 16);
        out.extend_from_slice(&cookie.to_le_bytes());
        let run_bytes = (kept_n as usize).div_ceil(8);
        let run_at = out.len();
        out.resize(out.len() + run_bytes, 0);
        for (kept_index, &i) in kept.iter().enumerate() {
            if header.is_run(data, i) {
                out[run_at + kept_index / 8] |= 1u8 << (kept_index % 8);
            }
        }
    } else {
        out.extend_from_slice(&COOKIE_NO_RUN.to_le_bytes());
        out.extend_from_slice(&kept_n.to_le_bytes());
    }

    for &i in &kept {
        let pair_at = header.pairs_offset + i * 4;
        out.extend_from_slice(data.get(pair_at..pair_at + 4)?);
    }

    let spans = container_spans(data, header)?;
    let write_offsets = !any_kept_run || kept_n >= NO_OFFSET_THRESHOLD;
    if write_offsets {
        // Offsets count from the start of the portable buffer, and the first
        // container begins immediately after this table.
        let offsets_at = out.len();
        out.resize(out.len() + kept.len() * 4, 0);
        let mut cursor = out.len() as u32;
        for (kept_index, &i) in kept.iter().enumerate() {
            out[offsets_at + kept_index * 4..offsets_at + kept_index * 4 + 4]
                .copy_from_slice(&cursor.to_le_bytes());
            let span = spans.get(i).cloned()?;
            cursor += span.len() as u32;
        }
    }
    for &i in &kept {
        let span = spans.get(i).cloned()?;
        out.extend_from_slice(data.get(span)?);
    }
    Some(())
}

/// Byte range of each container body inside `data`.
fn container_spans(data: &[u8], header: &PortableHeader) -> Option<Vec<std::ops::Range<usize>>> {
    let n = header.n_containers as usize;
    let mut spans = Vec::with_capacity(n);
    if let Some(offsets_at) = header.offsets_offset {
        for i in 0..n {
            let start = read_u32(data, offsets_at + i * 4)? as usize;
            let end = if i + 1 == n {
                data.len()
            } else {
                read_u32(data, offsets_at + (i + 1) * 4)? as usize
            };
            if start > end || end > data.len() || start < header.containers_offset {
                return None;
            }
            spans.push(start..end);
        }
        return Some(spans);
    }

    let mut cursor = header.containers_offset;
    for i in 0..n {
        let len = body_len(data, header, i, cursor)?;
        let end = cursor + len;
        if end > data.len() {
            return None;
        }
        spans.push(cursor..end);
        cursor = end;
    }
    Some(spans)
}

/// Length of one container body. Run containers store `n_runs` in the body,
/// so a walk with no offset table reads that count at `cursor`.
fn body_len(data: &[u8], header: &PortableHeader, index: usize, cursor: usize) -> Option<usize> {
    if header.is_run(data, index) {
        let n_runs = read_u16(data, cursor)? as usize;
        return Some(2 + n_runs * 4);
    }
    let card = header.card_minus_one(data, index)? as u32 + 1;
    if card <= ARRAY_CARD_LIMIT {
        Some(card as usize * 2)
    } else {
        Some(BITMAP_CONTAINER_BYTES)
    }
}

fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    let bytes: [u8; 2] = data.get(offset..offset + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container_scope::{ContainerScope, CONTAINER_WIDTH};

    fn bitmap_with(kind: &str, key: u32) -> Bitmap {
        let base = key * CONTAINER_WIDTH;
        let mut bitmap = Bitmap::new();
        match kind {
            "array" => {
                bitmap.add(base + 1);
                bitmap.add(base + 7);
                bitmap.add(base + 40);
            }
            "bitmap" => {
                for i in 0..5000 {
                    bitmap.add(base + i);
                }
            }
            "run" => {
                bitmap.add_range(base + 10..base + 8000);
            }
            _ => panic!("unknown container kind {kind}"),
        }
        bitmap
    }

    fn scoped_equals_removed(full: &Bitmap, scope: &ContainerScope) {
        let bytes = full.serialize::<Portable>();
        let decoded = deserialize_scoped(&bytes, scope)
            .expect("scoped decode")
            .bitmap;
        let mut expected = full.clone();
        if !scope.is_full() {
            let mut drop = Bitmap::new();
            for index in full.iter() {
                let key = (index / CONTAINER_WIDTH) as u16;
                if !scope.contains_key(key) {
                    drop.add(index);
                }
            }
            expected -= &drop;
        }
        assert_eq!(decoded, expected);
    }

    #[test]
    fn scoped_decode_matches_full_decode_with_out_of_scope_containers_removed() {
        let kinds = ["array", "bitmap", "run"];
        // Fewer than 4 containers (no offset header on the run cookie) and at
        // least 4 (offset header on both cookies).
        for n_containers in [1usize, 3, 4, 6] {
            for scope_mode in ["none", "some", "all"] {
                let mut full = Bitmap::new();
                for (i, kind) in kinds.iter().cycle().take(n_containers).enumerate() {
                    full |= &bitmap_with(kind, i as u32);
                }
                let master_len = (n_containers as u32) * CONTAINER_WIDTH;
                let samples = match scope_mode {
                    "none" => Bitmap::new(),
                    "some" => {
                        let mut samples = Bitmap::new();
                        samples.add(1);
                        if n_containers > 2 {
                            samples.add(2 * CONTAINER_WIDTH + 3);
                        }
                        samples
                    }
                    "all" => Bitmap::from_range(0..master_len),
                    _ => unreachable!(),
                };
                let scope = ContainerScope::from_samples(&samples, master_len);
                scoped_equals_removed(&full, &scope);
            }
        }
    }

    #[test]
    fn empty_bitmap_round_trips_under_every_scope() {
        let empty = Bitmap::new();
        let bytes = empty.serialize::<Portable>();
        let scope = ContainerScope::from_samples(&Bitmap::of(&[1]), 100);
        assert_eq!(
            deserialize_scoped(&bytes, &scope).expect("empty").bitmap,
            empty
        );
        assert_eq!(
            deserialize_scoped(&bytes, &ContainerScope::full())
                .expect("full")
                .bitmap,
            empty
        );
    }

    #[test]
    fn malformed_buffers_are_rejected() {
        assert!(deserialize_scoped(&[], &ContainerScope::full()).is_none());
        assert!(deserialize_scoped(&[1, 2, 3], &ContainerScope::full()).is_none());
        let mut truncated = Bitmap::of(&[1, 2, 3]).serialize::<Portable>();
        truncated.truncate(truncated.len() / 2);
        let scope = ContainerScope::from_samples(&Bitmap::new(), CONTAINER_WIDTH * 4);
        assert!(deserialize_scoped(&truncated, &scope).is_none());
        assert!(deserialize_scoped(&truncated, &ContainerScope::full()).is_none());
    }
}
