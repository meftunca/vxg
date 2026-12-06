//! `vxg::bincol` — Zero-decompression binary columnar blocks and sorted B-Tree leaf pages.
//!
//! Designed for database and analytical storage engines (`SONP01` / `SONIDX04`) that want
//! VXG's compressed-domain philosophy on raw typed columns without outer LZ framing:
//! - [`Int64Block`] (`"VBI1"`): `Constant`, `Affine`, `BitPacked`, `PforDelta256` with
//!   $O(1)$ random cell access, closed-form Gauss / SIMD-tiled `SUM`/`MIN`/`MAX`, and
//!   zone-map-pruned compressed filtering directly on `mmap` slices.
//! - [`DictBytesBlock`] (`"VBD1"`): Sorted front-coded dictionary with 16-entry restart
//!   pointers + bit-packed `u16` code stream (`1..=12` bits/row) for zero-decode point
//!   lookups, single-pass dict predicate pushdown, and code-indexed `GROUP BY`.
//! - [`SortedLeafPage`] (`"VBL1"`): Zero-decode sorted B-Tree leaf pages (Subtype 0
//!   for unique `i64 -> u64`, Subtype 1 front-coded order-preserving key bytes -> sorted
//!   CTID posting lists) with optional inline 10-bit/key Split-Block Bloom filters.

pub mod dict;
pub mod int64;
pub mod leaf;

pub use dict::{DictBytesBlock, DictHeader};
pub use int64::{Int64Block, Int64Cmp, Int64Header, Int64Model};
pub use leaf::{LeafSubtype, SortedLeafPage};

use crate::{Error, Result};

/// Compute minimum bit-width (`0..=64`) needed to represent unsigned value `max_val`.
#[inline(always)]
pub const fn bit_width_u64(max_val: u64) -> u8 {
    if max_val == 0 {
        0
    } else {
        (64 - max_val.leading_zeros()) as u8
    }
}

/// Zigzag encode signed `i64` delta to unsigned `u64`.
#[inline(always)]
pub const fn zigzag_encode_i64(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

/// Zigzag decode unsigned `u64` back to signed `i64`.
#[inline(always)]
pub const fn zigzag_decode_i64(zz: u64) -> i64 {
    ((zz >> 1) as i64) ^ -((zz & 1) as i64)
}

#[inline(always)]
pub fn uleb64_len(mut v: u64) -> usize {
    let mut len = 1usize;
    while v >= 0x80 {
        v >>= 7;
        len += 1;
    }
    len
}

#[inline(always)]
pub fn put_uleb64(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            return;
        }
    }
}

#[inline(always)]
pub fn get_uleb64(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = *bytes.get(*pos).ok_or(Error::Truncated)?;
        *pos += 1;
        if shift == 63 && b > 1 {
            return Err(Error::InvalidFrame("bincol uleb64 overflow"));
        }
        v |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
    }
    Err(Error::InvalidFrame("bincol uleb64 overflow"))
}

/// Pack `vals.len()` unsigned values (`0 <= width <= 64`) in tightly bit-packed
/// little-endian order into `out`, appending 8 zero padding bytes for safe fast reads.
pub fn pack_bits_u64(vals: impl ExactSizeIterator<Item = u64>, width: u8, out: &mut Vec<u8>) {
    let n = vals.len();
    if width == 0 || n == 0 {
        return;
    }
    if width == 64 {
        out.reserve(n * 8);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return;
    }
    let total_bits = n * (width as usize);
    let data_bytes = total_bits.div_ceil(8);
    let base = out.len();
    out.resize(base + data_bytes + 8, 0);
    let mask = (1u64 << width) - 1;
    let mut bit_pos = 0usize;
    for v in vals {
        let masked = v & mask;
        let byte_idx = base + (bit_pos >> 3);
        let shift = (bit_pos & 7) as u32;
        let mut word = u64::from_le_bytes(out[byte_idx..byte_idx + 8].try_into().unwrap());
        word |= masked << shift;
        out[byte_idx..byte_idx + 8].copy_from_slice(&word.to_le_bytes());
        if shift + (width as u32) > 64 {
            // Spills into the 9th byte `out[byte_idx + 8]` (covered by +8 tail padding).
            out[byte_idx + 8] |= (masked >> (64 - shift)) as u8;
        }
        bit_pos += width as usize;
    }
}

/// Read element `idx` of `width` bits (`0 <= width <= 64`) from a buffer encoded by [`pack_bits_u64`].
#[inline(always)]
pub fn read_bits_u64(buf: &[u8], idx: usize, width: u8) -> Result<u64> {
    if width == 0 {
        return Ok(0);
    }
    if width == 64 {
        let off = idx.checked_mul(8).ok_or(Error::SizeOverflow)?;
        let slice = buf.get(off..off + 8).ok_or(Error::Truncated)?;
        return Ok(u64::from_le_bytes(slice.try_into().unwrap()));
    }
    let bit_pos = idx.checked_mul(width as usize).ok_or(Error::SizeOverflow)?;
    let byte_idx = bit_pos >> 3;
    let shift = (bit_pos & 7) as u32;
    let slice = buf.get(byte_idx..byte_idx + 8).ok_or(Error::Truncated)?;
    let w = u64::from_le_bytes(slice.try_into().unwrap());
    let mut val = w >> shift;
    if shift + (width as u32) > 64 {
        let hi = *buf.get(byte_idx + 8).ok_or(Error::Truncated)?;
        val |= u64::from(hi) << (64 - shift);
    }
    let mask = (1u64 << width) - 1;
    Ok(val & mask)
}

/// Unpack `count <= 256` consecutive values of `width` bits starting at element index `start_idx`.
#[inline]
pub fn unpack_tile_u64(
    buf: &[u8],
    start_idx: usize,
    count: usize,
    width: u8,
    dst: &mut [u64; 256],
) -> Result<()> {
    debug_assert!(count <= 256);
    if width == 0 {
        dst[..count].fill(0);
        return Ok(());
    }
    if width == 64 {
        let start_byte = start_idx.checked_mul(8).ok_or(Error::SizeOverflow)?;
        let end_byte = start_byte
            .checked_add(count * 8)
            .ok_or(Error::SizeOverflow)?;
        let slice = buf.get(start_byte..end_byte).ok_or(Error::Truncated)?;
        for (i, ch) in slice.chunks_exact(8).enumerate() {
            dst[i] = u64::from_le_bytes(ch.try_into().unwrap());
        }
        return Ok(());
    }
    let start_bit = start_idx
        .checked_mul(width as usize)
        .ok_or(Error::SizeOverflow)?;
    let end_byte_needed = (start_bit + count * (width as usize)).div_ceil(8);
    if end_byte_needed > buf.len() {
        return Err(Error::Truncated);
    }
    let mask = (1u64 << width) - 1;
    let mut bit_pos = start_bit;
    if width <= 57 && count > 0 {
        let last_bit = start_bit + (count - 1) * (width as usize);
        if ((last_bit >> 3) + 8) <= buf.len() {
            for slot in dst[..count].iter_mut() {
                let byte_idx = bit_pos >> 3;
                let shift = (bit_pos & 7) as u32;
                let w = u64::from_le_bytes(buf[byte_idx..byte_idx + 8].try_into().unwrap());
                *slot = (w >> shift) & mask;
                bit_pos += width as usize;
            }
            return Ok(());
        }
    }
    for slot in dst[..count].iter_mut() {
        let byte_idx = bit_pos >> 3;
        let shift = (bit_pos & 7) as u32;
        if byte_idx + 8 <= buf.len() {
            let w = u64::from_le_bytes(buf[byte_idx..byte_idx + 8].try_into().unwrap());
            let mut v = w >> shift;
            if shift + (width as u32) > 64 {
                let hi = *buf.get(byte_idx + 8).ok_or(Error::Truncated)?;
                v |= u64::from(hi) << (64 - shift);
            }
            *slot = v & mask;
        } else {
            let mut acc = 0u64;
            let rem = buf.len() - byte_idx;
            for b in 0..rem.min(8) {
                acc |= u64::from(buf[byte_idx + b]) << (b * 8);
            }
            *slot = (acc >> shift) & mask;
        }
        bit_pos += width as usize;
    }
    Ok(())
}

/// Bitmask for `rem_rows` valid trailing bits in a 64-row word (`1` = valid, `0` = padding).
#[inline(always)]
pub const fn tail_valid_mask(rem_rows: usize) -> u64 {
    if rem_rows >= 64 {
        u64::MAX
    } else if rem_rows == 0 {
        0
    } else {
        (1u64 << rem_rows) - 1
    }
}

/// Load 64 little-endian null bits at word index `word_idx` (`word_idx * 8` byte offset).
/// Bit `1` = NULL, bit `0` = non-null; returns `0` when absent or past EOF.
#[inline(always)]
pub fn null_word_64(null_bitmap_le: Option<&[u8]>, word_idx: usize) -> u64 {
    let Some(bytes) = null_bitmap_le else {
        return 0;
    };
    let off = word_idx.saturating_mul(8);
    if off >= bytes.len() {
        return 0;
    }
    if off + 8 <= bytes.len() {
        u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
    } else {
        let mut buf = [0u8; 8];
        let rem = bytes.len() - off;
        buf[..rem].copy_from_slice(&bytes[off..off + rem]);
        u64::from_le_bytes(buf)
    }
}

/// Check bit `row` in an optional little-endian `[u64]` byte-backed null bitmap.
/// Bit `1` = NULL, bit `0` = non-null.
#[inline(always)]
pub fn is_null_bit(null_bitmap_le: Option<&[u8]>, row: usize) -> bool {
    let Some(bytes) = null_bitmap_le else {
        return false;
    };
    let byte_idx = row >> 3;
    byte_idx < bytes.len() && ((bytes[byte_idx] >> (row & 7)) & 1) != 0
}

// ── Inline 256-bit Cache-Line Split-Block Bloom Filter ────────────────────────

const SPLIT_BLOCK_SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

#[inline(always)]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
pub(crate) fn bloom_hash_i64(v: i64) -> u64 {
    splitmix64((v as u64) ^ 0x1111_2222_3333_4444)
}

#[inline(always)]
pub(crate) fn bloom_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h ^ (bytes.len() as u64))
}

pub(crate) fn build_split_block_bloom(hashes: impl Iterator<Item = u64>, num_keys: usize) -> (u16, Vec<u8>) {
    let target_bits = num_keys.saturating_mul(10).max(256);
    let needed_blocks = target_bits.div_ceil(256);
    let num_blocks = needed_blocks.next_power_of_two().clamp(1, 2048);
    let mut words = vec![0u32; num_blocks * 8];
    let mask = num_blocks - 1;
    for h in hashes {
        let block_idx = ((h >> 32) as usize) & mask;
        let base = block_idx * 8;
        let key = h as u32;
        for j in 0..8 {
            let bit = key.wrapping_mul(SPLIT_BLOCK_SALT[j]) >> 27;
            words[base + j] |= 1u32 << bit;
        }
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    (num_blocks as u16, out)
}

#[inline(always)]
pub(crate) fn split_block_bloom_might_contain(bloom_bytes: &[u8], hash: u64) -> bool {
    let len = bloom_bytes.len();
    if len < 32 || (len & 31) != 0 {
        return true;
    }
    let num_blocks = len >> 5;
    if !num_blocks.is_power_of_two() {
        return true;
    }
    let block_idx = ((hash >> 32) as usize) & (num_blocks - 1);
    let base = block_idx << 5;
    let key = hash as u32;
    for j in 0..8 {
        let off = base + (j << 2);
        let word = u32::from_le_bytes(bloom_bytes[off..off + 4].try_into().unwrap());
        let bit = key.wrapping_mul(SPLIT_BLOCK_SALT[j]) >> 27;
        if (word & (1u32 << bit)) == 0 {
            return false;
        }
    }
    true
}
