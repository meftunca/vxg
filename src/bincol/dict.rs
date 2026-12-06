//! `DictBytesBlock` (`"VBD1"`): Sorted front-coded dictionary + bit-packed codes.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::checksum::crc32c;
use crate::{Error, Result};

use super::{
    bit_width_u64, get_uleb64, is_null_bit, null_word_64, pack_bits_u64, put_uleb64,
    read_bits_u64, tail_valid_mask, unpack_tile_u64,
};

pub const VBD1_MAGIC: &[u8; 4] = b"VBD1";
pub const VBD1_HEADER_LEN: usize = 24;
pub const VBD1_MAX_DICT_LEN: usize = 4_096;
const DEFAULT_RESTART_INTERVAL: u8 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictHeader {
    pub code_width: u8,
    pub restart_interval: u8,
    pub dict_len: u16,
    pub row_count: u32,
    pub dict_section_len: u32,
    pub restarts_offset: u32,
    pub body_crc32c: u32,
}

pub struct DictBytesBlock;

impl DictBytesBlock {
    #[inline]
    pub fn header(blob: &[u8]) -> Result<DictHeader> {
        if blob.len() < VBD1_HEADER_LEN {
            return Err(Error::Truncated);
        }
        if &blob[0..4] != VBD1_MAGIC {
            return Err(Error::InvalidFrame("bad VBD1 magic"));
        }
        let code_width = blob[4];
        let restart_interval = blob[5].max(1);
        let dict_len = u16::from_le_bytes(blob[6..8].try_into().unwrap());
        let row_count = u32::from_le_bytes(blob[8..12].try_into().unwrap());
        let dict_section_len = u32::from_le_bytes(blob[12..16].try_into().unwrap());
        let restarts_offset = u32::from_le_bytes(blob[16..20].try_into().unwrap());
        let body_crc32c = u32::from_le_bytes(blob[20..24].try_into().unwrap());
        if code_width > 16 || (dict_len as usize) > VBD1_MAX_DICT_LEN {
            return Err(Error::InvalidFrame("invalid VBD1 dictionary header"));
        }
        Ok(DictHeader {
            code_width,
            restart_interval,
            dict_len,
            row_count,
            dict_section_len,
            restarts_offset,
            body_crc32c,
        })
    }

    pub fn verify_crc(blob: &[u8]) -> Result<()> {
        let hdr = Self::header(blob)?;
        let actual = crc32c(&blob[VBD1_HEADER_LEN..]);
        if actual != hdr.body_crc32c {
            return Err(Error::Checksum { block: 0 });
        }
        Ok(())
    }

    #[inline]
    pub fn dict_len(blob: &[u8]) -> Result<usize> {
        Ok(Self::header(blob)?.dict_len as usize)
    }

    /// Encode sorted unique `dict` entries and per-row `orig_codes` (each `< dict.len()`) into `VBD1`.
    /// Entries are sorted lexicographically so dictionary lookups run via binary search on restarts.
    pub fn encode(dict: &[&[u8]], orig_codes: &[u16]) -> Result<Vec<u8>> {
        if dict.is_empty() || dict.len() > VBD1_MAX_DICT_LEN {
            return Err(Error::InvalidOption("VBD1 dict len must be 1..=4096"));
        }
        let row_count = u32::try_from(orig_codes.len()).map_err(|_| Error::SizeOverflow)?;

        // Sort dictionary entries lexicographically and build old -> new code remap.
        let mut order: Vec<usize> = (0..dict.len()).collect();
        order.sort_unstable_by(|&a, &b| dict[a].cmp(dict[b]));
        order.dedup_by(|a, b| dict[*a] == dict[*b]);
        let sorted_dict_len = order.len();
        let mut remap = vec![0u16; dict.len()];
        let mut sorted_entries: Vec<&[u8]> = Vec::with_capacity(sorted_dict_len);
        if order.len() == dict.len() {
            for (new_idx, &old_idx) in order.iter().enumerate() {
                remap[old_idx] = new_idx as u16;
                sorted_entries.push(dict[old_idx]);
            }
        } else {
            let mut by_bytes: HashMap<&[u8], u16> = HashMap::with_capacity(sorted_dict_len);
            for (new_idx, &old_idx) in order.iter().enumerate() {
                sorted_entries.push(dict[old_idx]);
                by_bytes.insert(dict[old_idx], new_idx as u16);
            }
            for (old_idx, &entry) in dict.iter().enumerate() {
                remap[old_idx] = by_bytes[entry];
            }
        }

        let code_width = if sorted_dict_len <= 1 {
            0u8
        } else {
            bit_width_u64((sorted_dict_len - 1) as u64)
        };
        let iv = DEFAULT_RESTART_INTERVAL as usize;
        let mut dict_stream = Vec::with_capacity(sorted_entries.len() * 12);
        let mut restarts: Vec<u32> = Vec::with_capacity(sorted_entries.len().div_ceil(iv));

        let mut prev: &[u8] = &[];
        for (i, &entry) in sorted_entries.iter().enumerate() {
            if i % iv == 0 {
                restarts.push(dict_stream.len() as u32);
                put_uleb64(&mut dict_stream, 0);
                put_uleb64(&mut dict_stream, entry.len() as u64);
                dict_stream.extend_from_slice(entry);
            } else {
                let common = prev
                    .iter()
                    .zip(entry.iter())
                    .take_while(|(x, y)| x == y)
                    .count();
                let suffix = &entry[common..];
                put_uleb64(&mut dict_stream, common as u64);
                put_uleb64(&mut dict_stream, suffix.len() as u64);
                dict_stream.extend_from_slice(suffix);
            }
            prev = entry;
        }

        let restarts_offset = u32::try_from(dict_stream.len()).map_err(|_| Error::SizeOverflow)?;
        let mut body = dict_stream;
        for r_off in restarts {
            body.extend_from_slice(&r_off.to_le_bytes());
        }
        let dict_section_len = u32::try_from(body.len()).map_err(|_| Error::SizeOverflow)?;

        for &c in orig_codes {
            if (c as usize) >= remap.len() {
                return Err(Error::InvalidOption("VBD1 code out of dict bounds"));
            }
        }
        pack_bits_u64(
            orig_codes.iter().map(|&c| u64::from(remap[c as usize])),
            code_width,
            &mut body,
        );

        let crc = crc32c(&body);
        let mut out = Vec::with_capacity(VBD1_HEADER_LEN + body.len());
        out.extend_from_slice(VBD1_MAGIC);
        out.push(code_width);
        out.push(DEFAULT_RESTART_INTERVAL);
        out.extend_from_slice(&(sorted_dict_len as u16).to_le_bytes());
        out.extend_from_slice(&row_count.to_le_bytes());
        out.extend_from_slice(&dict_section_len.to_le_bytes());
        out.extend_from_slice(&restarts_offset.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    #[inline]
    fn restart_entry_slice<'a>(
        dict_bytes: &'a [u8],
        restarts: &'a [u8],
        r_idx: usize,
    ) -> Result<(&'a [u8], usize)> {
        let off_bytes = restarts.get(r_idx * 4..r_idx * 4 + 4).ok_or(Error::Truncated)?;
        let off = u32::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
        let mut pos = off;
        let common = get_uleb64(dict_bytes, &mut pos)?;
        if common != 0 {
            return Err(Error::InvalidFrame("VBD1 restart common != 0"));
        }
        let slen = get_uleb64(dict_bytes, &mut pos)? as usize;
        let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
        let s = dict_bytes.get(pos..end).ok_or(Error::Truncated)?;
        Ok((s, end))
    }

    #[inline]
    fn split_sections(blob: &[u8]) -> Result<(DictHeader, &[u8], &[u8], &[u8])> {
        let hdr = Self::header(blob)?;
        let body = &blob[VBD1_HEADER_LEN..];
        let d_sec = hdr.dict_section_len as usize;
        let r_off = hdr.restarts_offset as usize;
        if r_off > d_sec || d_sec > body.len() {
            return Err(Error::Truncated);
        }
        let dict_bytes = &body[..r_off];
        let restarts = &body[r_off..d_sec];
        let codes_bytes = &body[d_sec..];
        Ok((hdr, dict_bytes, restarts, codes_bytes))
    }

    /// Reconstruct a single dictionary entry by sorted code into `out`.
    pub fn decode_dict_entry(blob: &[u8], code: u16, out: &mut Vec<u8>) -> Result<()> {
        let (hdr, dict_bytes, restarts, _) = Self::split_sections(blob)?;
        let target = code as usize;
        if target >= hdr.dict_len as usize {
            return Err(Error::InvalidOption("VBD1 dict code out of bounds"));
        }
        let iv = hdr.restart_interval as usize;
        let r_idx = target / iv;
        let rem = target % iv;
        let (first_entry, mut pos) = Self::restart_entry_slice(dict_bytes, restarts, r_idx)?;
        out.clear();
        out.extend_from_slice(first_entry);
        for _ in 0..rem {
            let common = get_uleb64(dict_bytes, &mut pos)? as usize;
            let slen = get_uleb64(dict_bytes, &mut pos)? as usize;
            if common > out.len() {
                return Err(Error::InvalidFrame("VBD1 prefix exceeds previous entry"));
            }
            out.truncate(common);
            let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
            let suf = dict_bytes.get(pos..end).ok_or(Error::Truncated)?;
            out.extend_from_slice(suf);
            pos = end;
        }
        Ok(())
    }

    /// $O(1)$ row lookup: reads the `code_width`-bit code at `row`, resolves front-coded entry into `out`.
    #[inline]
    pub fn get_into(blob: &[u8], row: usize, out: &mut Vec<u8>) -> Result<()> {
        let (hdr, _, _, codes_bytes) = Self::split_sections(blob)?;
        if row >= hdr.row_count as usize {
            return Err(Error::InvalidOption("row index out of bounds"));
        }
        let code = read_bits_u64(codes_bytes, row, hdr.code_width)? as u16;
        Self::decode_dict_entry(blob, code, out)
    }

    /// Decode all dictionary strings once into a `Vec<Vec<u8>>`.
    pub fn decode_all_dict(blob: &[u8]) -> Result<Vec<Vec<u8>>> {
        let (hdr, dict_bytes, _, _) = Self::split_sections(blob)?;
        let dict_len = hdr.dict_len as usize;
        let mut out = Vec::with_capacity(dict_len);
        let mut pos = 0usize;
        let mut cur = Vec::with_capacity(64);
        for _ in 0..dict_len {
            let common = get_uleb64(dict_bytes, &mut pos)? as usize;
            let slen = get_uleb64(dict_bytes, &mut pos)? as usize;
            if common > cur.len() {
                return Err(Error::InvalidFrame("VBD1 prefix exceeds previous entry"));
            }
            cur.truncate(common);
            let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
            cur.extend_from_slice(dict_bytes.get(pos..end).ok_or(Error::Truncated)?);
            pos = end;
            out.push(cur.clone());
        }
        Ok(out)
    }

    /// Decode all bit-packed codes (`u16`) cleanly in 256-row tiles.
    pub fn decode_all_codes(blob: &[u8]) -> Result<Vec<u16>> {
        let hdr = Self::header(blob)?;
        let mut out = Vec::with_capacity(hdr.row_count as usize);
        Self::scan_codes_256(blob, |_, tile| {
            out.extend_from_slice(tile);
        })?;
        Ok(out)
    }

    /// Stream `row_count` dictionary codes in 256-row stack tiles (`0` String allocs).
    pub fn scan_codes_256(blob: &[u8], mut f: impl FnMut(usize, &[u16])) -> Result<()> {
        let (hdr, _, _, codes_bytes) = Self::split_sections(blob)?;
        let n = hdr.row_count as usize;
        if n == 0 {
            return Ok(());
        }
        let mut u_buf = [0u64; 256];
        let mut c_buf = [0u16; 256];
        let mut start = 0usize;
        while start < n {
            let cnt = (n - start).min(256);
            unpack_tile_u64(codes_bytes, start, cnt, hdr.code_width, &mut u_buf)?;
            for i in 0..cnt {
                c_buf[i] = u_buf[i] as u16;
            }
            f(start, &c_buf[..cnt]);
            start += cnt;
        }
        Ok(())
    }

    /// Read a single `u16` dictionary code at `row` in $O(1)$.
    #[inline]
    pub fn read_code(blob: &[u8], row: usize) -> Result<u16> {
        let (hdr, _, _, codes_bytes) = Self::split_sections(blob)?;
        if row >= hdr.row_count as usize {
            return Err(Error::InvalidOption("row index out of bounds"));
        }
        Ok(read_bits_u64(codes_bytes, row, hdr.code_width)? as u16)
    }

    /// Unpack up to 256 consecutive dictionary codes starting at `start_row` into stack `dst`.
    /// Returns the number of unpacked codes (`0` when `start_row >= row_count`).
    #[inline]
    pub fn unpack_codes_tile_256(
        blob: &[u8],
        start_row: usize,
        dst: &mut [u16; 256],
    ) -> Result<usize> {
        let (hdr, _, _, codes_bytes) = Self::split_sections(blob)?;
        let n = hdr.row_count as usize;
        if start_row >= n {
            return Ok(0);
        }
        let cnt = (n - start_row).min(256);
        let mut u_buf = [0u64; 256];
        unpack_tile_u64(codes_bytes, start_row, cnt, hdr.code_width, &mut u_buf)?;
        for i in 0..cnt {
            dst[i] = u_buf[i] as u16;
        }
        Ok(cnt)
    }

    /// Binary search the sorted front-coded dictionary for `target`, returning its `u16` code if present.
    pub fn find_code_eq(blob: &[u8], target: &[u8]) -> Result<Option<u16>> {
        let (hdr, dict_bytes, restarts, _) = Self::split_sections(blob)?;
        let dict_len = hdr.dict_len as usize;
        if dict_len == 0 {
            return Ok(None);
        }
        let iv = hdr.restart_interval as usize;
        let num_restarts = dict_len.div_ceil(iv);
        if restarts.len() < num_restarts * 4 {
            return Err(Error::Truncated);
        }

        // Binary search restart blocks for rightmost restart <= target.
        let (mut lo, mut hi) = (0usize, num_restarts);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (entry, _) = Self::restart_entry_slice(dict_bytes, restarts, mid)?;
            match entry.cmp(target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => return Ok(Some((mid * iv) as u16)),
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        let r_idx = lo - 1;
        let group_start = r_idx * iv;
        let group_len = (dict_len - group_start).min(iv);
        let (first_entry, mut pos) = Self::restart_entry_slice(dict_bytes, restarts, r_idx)?;
        let mut scratch = first_entry.to_vec();
        for step in 1..group_len {
            let common = get_uleb64(dict_bytes, &mut pos)? as usize;
            let slen = get_uleb64(dict_bytes, &mut pos)? as usize;
            if common > scratch.len() {
                return Err(Error::InvalidFrame("VBD1 prefix exceeds previous entry"));
            }
            scratch.truncate(common);
            let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
            scratch.extend_from_slice(dict_bytes.get(pos..end).ok_or(Error::Truncated)?);
            pos = end;
            match scratch.as_slice().cmp(target) {
                Ordering::Equal => return Ok(Some((group_start + step) as u16)),
                Ordering::Greater => return Ok(None),
                Ordering::Less => {}
            }
        }
        Ok(None)
    }

    /// Equality filter: resolves `target` once to `code: u16`, then scans tightly bit-packed codes.
    pub fn filter_eq(
        blob: &[u8],
        target: &[u8],
        null_bitmap: Option<&[u8]>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let Some(target_code) = Self::find_code_eq(blob, target)? else {
            return Ok(());
        };
        Self::scan_codes_256(blob, |base_row, codes| {
            for (i, &c) in codes.iter().enumerate() {
                if c == target_code && !is_null_bit(null_bitmap, base_row + i) {
                    out.push((base_row + i) as u32);
                }
            }
        })
    }

    /// Evaluate an arbitrary string predicate once per unique dictionary entry (<= 4096 evals)
    /// into a stack `[u64; 64]` bitset, then scan codes with ZERO string comparisons!
    pub fn filter_pred_dict(
        blob: &[u8],
        mut pred: impl FnMut(&[u8]) -> bool,
        null_bitmap: Option<&[u8]>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let (hdr, dict_bytes, _, _) = Self::split_sections(blob)?;
        let dict_len = hdr.dict_len as usize;
        let mut match_bits = [0u64; 64]; // 4096 bits
        let mut any_match = false;
        let mut pos = 0usize;
        let mut cur = Vec::with_capacity(64);
        for code in 0..dict_len {
            let common = get_uleb64(dict_bytes, &mut pos)? as usize;
            let slen = get_uleb64(dict_bytes, &mut pos)? as usize;
            if common > cur.len() {
                return Err(Error::InvalidFrame("VBD1 prefix exceeds previous entry"));
            }
            cur.truncate(common);
            let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
            cur.extend_from_slice(dict_bytes.get(pos..end).ok_or(Error::Truncated)?);
            pos = end;
            if pred(&cur) {
                match_bits[code >> 6] |= 1u64 << (code & 63);
                any_match = true;
            }
        }
        if !any_match {
            return Ok(());
        }
        Self::scan_codes_256(blob, |base_row, codes| {
            for (i, &c) in codes.iter().enumerate() {
                let ci = c as usize;
                if (match_bits[ci >> 6] >> (ci & 63)) & 1 != 0
                    && !is_null_bit(null_bitmap, base_row + i)
                {
                    out.push((base_row + i) as u32);
                }
            }
        })
    }

    #[inline]
    fn write_constant_code_mask(
        n: usize,
        matched: bool,
        null_bitmap: Option<&[u8]>,
        mask: &mut [u64],
        intersect: bool,
    ) -> bool {
        let words = n.div_ceil(64);
        if !matched {
            mask[..words].fill(0);
            return false;
        }
        let mut any = 0u64;
        for w in 0..words {
            let cnt = (n - w * 64).min(64);
            let word = tail_valid_mask(cnt) & !null_word_64(null_bitmap, w);
            if intersect {
                mask[w] &= word;
            } else {
                mask[w] = word;
            }
            any |= mask[w];
        }
        any != 0
    }

    /// Equality filter into a caller-provided 64-bit word bitmask (`words = row_count.div_ceil(64)`).
    /// When `intersect == true`, skips words where `mask[w] == 0` and ANDs into existing bits.
    /// Returns `true` if any bit remains set in `mask[..words]`.
    pub fn filter_eq_mask(
        blob: &[u8],
        target: &[u8],
        null_bitmap: Option<&[u8]>,
        mask: &mut [u64],
        intersect: bool,
    ) -> Result<bool> {
        let (hdr, _, _, codes_bytes) = Self::split_sections(blob)?;
        let n = hdr.row_count as usize;
        let words = n.div_ceil(64);
        if mask.len() < words {
            return Err(Error::InvalidOption("mask slice shorter than VBD1 words"));
        }
        if n == 0 {
            return Ok(false);
        }
        let Some(target_code) = Self::find_code_eq(blob, target)? else {
            mask[..words].fill(0);
            return Ok(false);
        };
        let width = hdr.code_width;
        if width == 0 {
            return Ok(Self::write_constant_code_mask(
                n,
                target_code == 0,
                null_bitmap,
                mask,
                intersect,
            ));
        }

        let target_u64 = u64::from(target_code);
        let code_mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
        let width_usize = width as usize;
        let mut any = 0u64;
        for w in 0..words {
            if intersect && mask[w] == 0 {
                continue;
            }
            let base = w * 64;
            let cnt = (n - base).min(64);
            let valid = tail_valid_mask(cnt);
            let mut word = 0u64;
            let start_bit = base * width_usize;
            let last_bit = start_bit + (cnt - 1) * width_usize;
            if width <= 57 && ((last_bit >> 3) + 8) <= codes_bytes.len() {
                let mut bit_pos = start_bit;
                for b in 0..cnt {
                    let byte_idx = bit_pos >> 3;
                    let shift = (bit_pos & 7) as u32;
                    let raw =
                        u64::from_le_bytes(codes_bytes[byte_idx..byte_idx + 8].try_into().unwrap());
                    let code = (raw >> shift) & code_mask;
                    word |= u64::from(code == target_u64) << b;
                    bit_pos += width_usize;
                }
            } else {
                for b in 0..cnt {
                    let code = read_bits_u64(codes_bytes, base + b, width)?;
                    word |= u64::from(code == target_u64) << b;
                }
            }
            word &= !null_word_64(null_bitmap, w) & valid;
            if intersect {
                mask[w] &= word;
            } else {
                mask[w] = word;
            }
            any |= mask[w];
        }
        Ok(any != 0)
    }

    /// Evaluate an arbitrary dictionary predicate once per unique entry (`<= 4096`), then write
    /// or intersect matching non-null row bits into `mask[..row_count.div_ceil(64)]`.
    pub fn filter_pred_dict_mask(
        blob: &[u8],
        mut pred: impl FnMut(&[u8]) -> bool,
        null_bitmap: Option<&[u8]>,
        mask: &mut [u64],
        intersect: bool,
    ) -> Result<bool> {
        let (hdr, dict_bytes, _, codes_bytes) = Self::split_sections(blob)?;
        let n = hdr.row_count as usize;
        let words = n.div_ceil(64);
        if mask.len() < words {
            return Err(Error::InvalidOption("mask slice shorter than VBD1 words"));
        }
        if n == 0 {
            return Ok(false);
        }
        let dict_len = hdr.dict_len as usize;
        let mut match_bits = [0u64; 64];
        let mut any_match = false;
        let mut pos = 0usize;
        let mut cur = Vec::with_capacity(64);
        for code in 0..dict_len {
            let common = get_uleb64(dict_bytes, &mut pos)? as usize;
            let slen = get_uleb64(dict_bytes, &mut pos)? as usize;
            if common > cur.len() {
                return Err(Error::InvalidFrame("VBD1 prefix exceeds previous entry"));
            }
            cur.truncate(common);
            let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
            cur.extend_from_slice(dict_bytes.get(pos..end).ok_or(Error::Truncated)?);
            pos = end;
            if pred(&cur) {
                match_bits[code >> 6] |= 1u64 << (code & 63);
                any_match = true;
            }
        }
        if !any_match {
            mask[..words].fill(0);
            return Ok(false);
        }
        let width = hdr.code_width;
        if width == 0 {
            return Ok(Self::write_constant_code_mask(
                n,
                (match_bits[0] & 1) != 0,
                null_bitmap,
                mask,
                intersect,
            ));
        }

        let code_mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
        let width_usize = width as usize;
        let mut any = 0u64;
        for w in 0..words {
            if intersect && mask[w] == 0 {
                continue;
            }
            let base = w * 64;
            let cnt = (n - base).min(64);
            let valid = tail_valid_mask(cnt);
            let mut word = 0u64;
            let start_bit = base * width_usize;
            let last_bit = start_bit + (cnt - 1) * width_usize;
            if width <= 57 && ((last_bit >> 3) + 8) <= codes_bytes.len() {
                let mut bit_pos = start_bit;
                for b in 0..cnt {
                    let byte_idx = bit_pos >> 3;
                    let shift = (bit_pos & 7) as u32;
                    let raw =
                        u64::from_le_bytes(codes_bytes[byte_idx..byte_idx + 8].try_into().unwrap());
                    let ci = ((raw >> shift) & code_mask) as usize;
                    word |= ((match_bits[ci >> 6] >> (ci & 63)) & 1) << b;
                    bit_pos += width_usize;
                }
            } else {
                for b in 0..cnt {
                    let ci = read_bits_u64(codes_bytes, base + b, width)? as usize;
                    word |= ((match_bits[ci >> 6] >> (ci & 63)) & 1) << b;
                }
            }
            word &= !null_word_64(null_bitmap, w) & valid;
            if intersect {
                mask[w] &= word;
            } else {
                mask[w] = word;
            }
            any |= mask[w];
        }
        Ok(any != 0)
    }
}
