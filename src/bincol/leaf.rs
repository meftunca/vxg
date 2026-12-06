//! `SortedLeafPage` (`"VBL1"`): Zero-decode sorted B-Tree leaf pages.
//!
//! - **Subtype 0 (`Int64Unique`):** Inline 10-bit/key Split-Block Bloom filter + 16-entry
//!   restart table (`[key: i64, ctid: u64, delta_off: u32]`) + delta-varint stream.
//!   Enables zero-allocation, zero-decompression `lookup_i64` directly on `mmap`.
//! - **Subtype 1 (`FrontCodedGeneric`):** Order-preserving byte keys + sorted delta-varint
//!   CTID posting lists, with 16-entry restart table (`[entry_off: u32]`) and optional Bloom.

use std::cmp::Ordering;

use crate::{Error, Result};

use super::{
    bloom_hash_bytes, bloom_hash_i64, build_split_block_bloom, get_uleb64, put_uleb64,
    split_block_bloom_might_contain, zigzag_decode_i64, zigzag_encode_i64,
};

pub const VBL1_MAGIC: &[u8; 4] = b"VBL1";
pub const VBL1_HEADER_LEN: usize = 20;
const RESTART_INTERVAL: usize = 16;
const INT64_RESTART_BYTES: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LeafSubtype {
    Int64Unique = 0,
    FrontCodedGeneric = 1,
}

impl LeafSubtype {
    #[inline]
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Int64Unique),
            1 => Ok(Self::FrontCodedGeneric),
            _ => Err(Error::InvalidFrame("unknown VBL1 subtype")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct LeafHeader {
    subtype: LeafSubtype,
    restart_iv: usize,
    count: usize,
    num_restarts: usize,
    bloom_len: usize,
    restarts_off: usize,
    data_off: usize,
}

pub struct SortedLeafPage;

impl SortedLeafPage {
    #[inline]
    fn parse_header(blob: &[u8]) -> Result<LeafHeader> {
        if blob.len() < VBL1_HEADER_LEN {
            return Err(Error::Truncated);
        }
        if &blob[0..4] != VBL1_MAGIC {
            return Err(Error::InvalidFrame("bad VBL1 magic"));
        }
        let subtype = LeafSubtype::from_u8(blob[4])?;
        let restart_iv = blob[5].max(1) as usize;
        let count = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
        let num_restarts = u16::from_le_bytes(blob[12..14].try_into().unwrap()) as usize;
        let bloom_blocks = u16::from_le_bytes(blob[14..16].try_into().unwrap()) as usize;
        let data_off = u32::from_le_bytes(blob[16..20].try_into().unwrap()) as usize;
        let bloom_len = bloom_blocks * 32;
        let restarts_off = VBL1_HEADER_LEN + bloom_len;
        if restarts_off > data_off || data_off > blob.len() {
            return Err(Error::Truncated);
        }
        Ok(LeafHeader {
            subtype,
            restart_iv,
            count,
            num_restarts,
            bloom_len,
            restarts_off,
            data_off,
        })
    }

    #[inline]
    pub fn subtype(blob: &[u8]) -> Result<LeafSubtype> {
        Ok(Self::parse_header(blob)?.subtype)
    }

    #[inline]
    pub fn count(blob: &[u8]) -> Result<usize> {
        Ok(Self::parse_header(blob)?.count)
    }

    // ── Subtype 0: Int64Unique ────────────────────────────────────────────────

    /// Encode strictly ascending `(key, ctid)` pairs into a `VBL1` Subtype-0 leaf page.
    pub fn encode_int64_unique(entries: &[(i64, u64)], with_bloom: bool) -> Result<Vec<u8>> {
        let count = u32::try_from(entries.len()).map_err(|_| Error::SizeOverflow)?;
        if entries.is_empty() {
            let mut out = Vec::with_capacity(VBL1_HEADER_LEN);
            out.extend_from_slice(VBL1_MAGIC);
            out.push(LeafSubtype::Int64Unique as u8);
            out.push(RESTART_INTERVAL as u8);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(VBL1_HEADER_LEN as u32).to_le_bytes());
            return Ok(out);
        }
        for w in entries.windows(2) {
            if w[0].0 >= w[1].0 {
                return Err(Error::InvalidOption(
                    "VBL1 Int64Unique entries must be strictly ascending",
                ));
            }
        }

        let (bloom_blocks, bloom_bytes) = if with_bloom && entries.len() >= 16 {
            build_split_block_bloom(entries.iter().map(|&(k, _)| bloom_hash_i64(k)), entries.len())
        } else {
            (0u16, Vec::new())
        };

        let num_restarts = entries.len().div_ceil(RESTART_INTERVAL);
        let mut restarts = Vec::with_capacity(num_restarts * INT64_RESTART_BYTES);
        let mut delta_stream = Vec::with_capacity(entries.len() * 3);

        let (mut prev_k, mut prev_c) = (0i64, 0u64);
        for (i, &(k, c)) in entries.iter().enumerate() {
            if i % RESTART_INTERVAL == 0 {
                let d_off = u32::try_from(delta_stream.len()).map_err(|_| Error::SizeOverflow)?;
                restarts.extend_from_slice(&k.to_le_bytes());
                restarts.extend_from_slice(&c.to_le_bytes());
                restarts.extend_from_slice(&d_off.to_le_bytes());
                prev_k = k;
                prev_c = c;
            } else {
                let kd = (k as u64).wrapping_sub(prev_k as u64);
                let cd = c.wrapping_sub(prev_c) as i64;
                put_uleb64(&mut delta_stream, kd);
                put_uleb64(&mut delta_stream, zigzag_encode_i64(cd));
                prev_k = k;
                prev_c = c;
            }
        }

        let data_off = VBL1_HEADER_LEN + bloom_bytes.len() + restarts.len();
        let data_off_u32 = u32::try_from(data_off).map_err(|_| Error::SizeOverflow)?;
        let mut out = Vec::with_capacity(data_off + delta_stream.len());
        out.extend_from_slice(VBL1_MAGIC);
        out.push(LeafSubtype::Int64Unique as u8);
        out.push(RESTART_INTERVAL as u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&(num_restarts as u16).to_le_bytes());
        out.extend_from_slice(&bloom_blocks.to_le_bytes());
        out.extend_from_slice(&data_off_u32.to_le_bytes());
        out.extend_from_slice(&bloom_bytes);
        out.extend_from_slice(&restarts);
        out.extend_from_slice(&delta_stream);
        Ok(out)
    }

    #[inline(always)]
    fn read_i64_restart(restarts: &[u8], idx: usize) -> Result<(i64, u64, usize)> {
        let off = idx * INT64_RESTART_BYTES;
        let rec = restarts.get(off..off + INT64_RESTART_BYTES).ok_or(Error::Truncated)?;
        let k = i64::from_le_bytes(rec[0..8].try_into().unwrap());
        let c = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        let d_off = u32::from_le_bytes(rec[16..20].try_into().unwrap()) as usize;
        Ok((k, c, d_off))
    }

    /// Zero-allocation, zero-decompression `i64 -> ctid` lookup directly on compressed `&[u8]`.
    #[inline]
    pub fn lookup_i64(blob: &[u8], target: i64) -> Result<Option<u64>> {
        let hdr = Self::parse_header(blob)?;
        if hdr.subtype != LeafSubtype::Int64Unique {
            return Err(Error::InvalidOption("expected VBL1 Int64Unique subtype"));
        }
        if hdr.count == 0 {
            return Ok(None);
        }
        if hdr.bloom_len >= 32 {
            let bloom = &blob[VBL1_HEADER_LEN..hdr.restarts_off];
            if !split_block_bloom_might_contain(bloom, bloom_hash_i64(target)) {
                return Ok(None);
            }
        }
        let restarts = &blob[hdr.restarts_off..hdr.data_off];
        if restarts.len() < hdr.num_restarts * INT64_RESTART_BYTES {
            return Err(Error::Truncated);
        }
        let data = &blob[hdr.data_off..];

        let (mut lo, mut hi) = (0usize, hdr.num_restarts);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (rk, rc, _) = Self::read_i64_restart(restarts, mid)?;
            match rk.cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => return Ok(Some(rc)),
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        let r_idx = lo - 1;
        let (mut cur_k, mut cur_c, mut pos) = Self::read_i64_restart(restarts, r_idx)?;
        let group_len = (hdr.count - r_idx * hdr.restart_iv).min(hdr.restart_iv);
        for _ in 1..group_len {
            let kd = get_uleb64(data, &mut pos)?;
            let cd = zigzag_decode_i64(get_uleb64(data, &mut pos)?);
            cur_k = (cur_k as u64).wrapping_add(kd) as i64;
            cur_c = cur_c.wrapping_add(cd as u64);
            match cur_k.cmp(&target) {
                Ordering::Equal => return Ok(Some(cur_c)),
                Ordering::Greater => return Ok(None),
                Ordering::Less => {}
            }
        }
        Ok(None)
    }

    /// Stream `(key, ctid)` entries in `[lo..hi]` directly from a `VBL1` Subtype-0 leaf page.
    pub fn range_i64(
        blob: &[u8],
        lo: Option<(i64, bool)>,
        hi: Option<(i64, bool)>,
        mut f: impl FnMut(i64, u64) -> bool,
    ) -> Result<()> {
        let hdr = Self::parse_header(blob)?;
        if hdr.subtype != LeafSubtype::Int64Unique {
            return Err(Error::InvalidOption("expected VBL1 Int64Unique subtype"));
        }
        if hdr.count == 0 {
            return Ok(());
        }
        let restarts = &blob[hdr.restarts_off..hdr.data_off];
        if restarts.len() < hdr.num_restarts * INT64_RESTART_BYTES {
            return Err(Error::Truncated);
        }
        let data = &blob[hdr.data_off..];

        let start_restart = if let Some((lo_k, _)) = lo {
            let (mut l, mut h) = (0usize, hdr.num_restarts);
            while l < h {
                let m = l + (h - l) / 2;
                let (rk, _, _) = Self::read_i64_restart(restarts, m)?;
                if rk < lo_k {
                    l = m + 1;
                } else {
                    h = m;
                }
            }
            l.saturating_sub(1)
        } else {
            0
        };

        for r_idx in start_restart..hdr.num_restarts {
            let (mut cur_k, mut cur_c, mut pos) = Self::read_i64_restart(restarts, r_idx)?;
            let group_len = (hdr.count - r_idx * hdr.restart_iv).min(hdr.restart_iv);
            for step in 0..group_len {
                if step > 0 {
                    let kd = get_uleb64(data, &mut pos)?;
                    let cd = zigzag_decode_i64(get_uleb64(data, &mut pos)?);
                    cur_k = (cur_k as u64).wrapping_add(kd) as i64;
                    cur_c = cur_c.wrapping_add(cd as u64);
                }
                if let Some((lo_k, lo_inc)) = lo {
                    if if lo_inc { cur_k < lo_k } else { cur_k <= lo_k } {
                        continue;
                    }
                }
                if let Some((hi_k, hi_inc)) = hi {
                    if if hi_inc { cur_k > hi_k } else { cur_k >= hi_k } {
                        return Ok(());
                    }
                }
                if !f(cur_k, cur_c) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    pub fn decode_all_i64(blob: &[u8]) -> Result<Vec<(i64, u64)>> {
        let hdr = Self::parse_header(blob)?;
        let mut out = Vec::with_capacity(hdr.count);
        Self::range_i64(blob, None, None, |k, c| {
            out.push((k, c));
            true
        })?;
        Ok(out)
    }

    // ── Subtype 1: FrontCodedGeneric ──────────────────────────────────────────

    /// Encode strictly ascending `(order_preserving_key_bytes, sorted_ctids)` entries into
    /// a `VBL1` Subtype-1 front-coded leaf page.
    pub fn encode_front_coded<K: AsRef<[u8]>, C: AsRef<[u64]>>(
        entries: &[(K, C)],
        with_bloom: bool,
    ) -> Result<Vec<u8>> {
        let count = u32::try_from(entries.len()).map_err(|_| Error::SizeOverflow)?;
        if entries.is_empty() {
            let mut out = Vec::with_capacity(VBL1_HEADER_LEN);
            out.extend_from_slice(VBL1_MAGIC);
            out.push(LeafSubtype::FrontCodedGeneric as u8);
            out.push(RESTART_INTERVAL as u8);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(VBL1_HEADER_LEN as u32).to_le_bytes());
            return Ok(out);
        }
        for w in entries.windows(2) {
            if w[0].0.as_ref() >= w[1].0.as_ref() {
                return Err(Error::InvalidOption(
                    "VBL1 FrontCodedGeneric keys must be strictly ascending",
                ));
            }
        }

        let (bloom_blocks, bloom_bytes) = if with_bloom && entries.len() >= 16 {
            build_split_block_bloom(
                entries.iter().map(|(k, _)| bloom_hash_bytes(k.as_ref())),
                entries.len(),
            )
        } else {
            (0u16, Vec::new())
        };

        let num_restarts = entries.len().div_ceil(RESTART_INTERVAL);
        let mut restarts = Vec::with_capacity(num_restarts * 4);
        let mut stream = Vec::with_capacity(entries.len() * 16);
        let mut prev_key: &[u8] = &[];

        for (i, (k_ref, ctids_ref)) in entries.iter().enumerate() {
            let k = k_ref.as_ref();
            let ctids = ctids_ref.as_ref();
            if i % RESTART_INTERVAL == 0 {
                let off = u32::try_from(stream.len()).map_err(|_| Error::SizeOverflow)?;
                restarts.extend_from_slice(&off.to_le_bytes());
                put_uleb64(&mut stream, 0);
                put_uleb64(&mut stream, k.len() as u64);
                stream.extend_from_slice(k);
            } else {
                let common = prev_key
                    .iter()
                    .zip(k.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let suffix = &k[common..];
                put_uleb64(&mut stream, common as u64);
                put_uleb64(&mut stream, suffix.len() as u64);
                stream.extend_from_slice(suffix);
            }
            put_uleb64(&mut stream, ctids.len() as u64);
            let mut prev_c = 0u64;
            for (ci, &c) in ctids.iter().enumerate() {
                if ci == 0 {
                    put_uleb64(&mut stream, c);
                } else {
                    put_uleb64(&mut stream, c.wrapping_sub(prev_c));
                }
                prev_c = c;
            }
            prev_key = k;
        }

        let data_off = VBL1_HEADER_LEN + bloom_bytes.len() + restarts.len();
        let data_off_u32 = u32::try_from(data_off).map_err(|_| Error::SizeOverflow)?;
        let mut out = Vec::with_capacity(data_off + stream.len());
        out.extend_from_slice(VBL1_MAGIC);
        out.push(LeafSubtype::FrontCodedGeneric as u8);
        out.push(RESTART_INTERVAL as u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&(num_restarts as u16).to_le_bytes());
        out.extend_from_slice(&bloom_blocks.to_le_bytes());
        out.extend_from_slice(&data_off_u32.to_le_bytes());
        out.extend_from_slice(&bloom_bytes);
        out.extend_from_slice(&restarts);
        out.extend_from_slice(&stream);
        Ok(out)
    }

    #[inline]
    fn read_generic_restart<'a>(
        data: &'a [u8],
        restarts: &'a [u8],
        r_idx: usize,
    ) -> Result<(&'a [u8], usize)> {
        let off_bytes = restarts.get(r_idx * 4..r_idx * 4 + 4).ok_or(Error::Truncated)?;
        let mut pos = u32::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
        let common = get_uleb64(data, &mut pos)?;
        if common != 0 {
            return Err(Error::InvalidFrame("VBL1 restart common != 0"));
        }
        let klen = get_uleb64(data, &mut pos)? as usize;
        let end = pos.checked_add(klen).ok_or(Error::SizeOverflow)?;
        let key_slice = data.get(pos..end).ok_or(Error::Truncated)?;
        Ok((key_slice, end))
    }

    #[inline]
    fn skip_ctids(data: &[u8], pos: &mut usize) -> Result<usize> {
        let cnt = get_uleb64(data, pos)? as usize;
        for _ in 0..cnt {
            let _ = get_uleb64(data, pos)?;
        }
        Ok(cnt)
    }

    #[inline]
    fn read_ctids_into(data: &[u8], pos: &mut usize, out: &mut Vec<u64>) -> Result<()> {
        let cnt = get_uleb64(data, pos)? as usize;
        out.reserve(cnt);
        let mut prev = 0u64;
        for i in 0..cnt {
            let v = get_uleb64(data, pos)?;
            let ctid = if i == 0 { v } else { prev.wrapping_add(v) };
            out.push(ctid);
            prev = ctid;
        }
        Ok(())
    }

    /// Find `key` directly on compressed bytes; returns `(matched, ctids_or_count)`.
    fn find_generic_match(
        blob: &[u8],
        key: &[u8],
        out_ctids: Option<&mut Vec<u64>>,
    ) -> Result<Option<u64>> {
        let hdr = Self::parse_header(blob)?;
        if hdr.subtype != LeafSubtype::FrontCodedGeneric {
            return Err(Error::InvalidOption("expected VBL1 FrontCodedGeneric subtype"));
        }
        if hdr.count == 0 {
            return Ok(None);
        }
        if hdr.bloom_len >= 32 {
            let bloom = &blob[VBL1_HEADER_LEN..hdr.restarts_off];
            if !split_block_bloom_might_contain(bloom, bloom_hash_bytes(key)) {
                return Ok(None);
            }
        }
        let restarts = &blob[hdr.restarts_off..hdr.data_off];
        if restarts.len() < hdr.num_restarts * 4 {
            return Err(Error::Truncated);
        }
        let data = &blob[hdr.data_off..];

        let (mut lo, mut hi) = (0usize, hdr.num_restarts);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (rkey, mut pos) = Self::read_generic_restart(data, restarts, mid)?;
            match rkey.cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => {
                    return if let Some(out) = out_ctids {
                        let before = out.len();
                        Self::read_ctids_into(data, &mut pos, out)?;
                        Ok(Some((out.len() - before) as u64))
                    } else {
                        Ok(Some(Self::skip_ctids(data, &mut pos)? as u64))
                    };
                }
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        let r_idx = lo - 1;
        let (first_key, mut pos) = Self::read_generic_restart(data, restarts, r_idx)?;
        let _ = Self::skip_ctids(data, &mut pos)?;
        let mut scratch = first_key.to_vec();
        let group_len = (hdr.count - r_idx * hdr.restart_iv).min(hdr.restart_iv);
        for _ in 1..group_len {
            let common = get_uleb64(data, &mut pos)? as usize;
            let slen = get_uleb64(data, &mut pos)? as usize;
            if common > scratch.len() {
                return Err(Error::InvalidFrame("VBL1 prefix exceeds previous key"));
            }
            scratch.truncate(common);
            let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
            scratch.extend_from_slice(data.get(pos..end).ok_or(Error::Truncated)?);
            pos = end;
            match scratch.as_slice().cmp(key) {
                Ordering::Equal => {
                    return if let Some(out) = out_ctids {
                        let before = out.len();
                        Self::read_ctids_into(data, &mut pos, out)?;
                        Ok(Some((out.len() - before) as u64))
                    } else {
                        Ok(Some(Self::skip_ctids(data, &mut pos)? as u64))
                    };
                }
                Ordering::Greater => return Ok(None),
                Ordering::Less => {
                    let _ = Self::skip_ctids(data, &mut pos)?;
                }
            }
        }
        Ok(None)
    }

    #[inline]
    pub fn lookup_key(blob: &[u8], key: &[u8], out_ctids: &mut Vec<u64>) -> Result<bool> {
        Ok(Self::find_generic_match(blob, key, Some(out_ctids))?.is_some())
    }

    #[inline]
    pub fn count_key(blob: &[u8], key: &[u8]) -> Result<u64> {
        Ok(Self::find_generic_match(blob, key, None)?.unwrap_or(0))
    }

    pub fn range_keys(
        blob: &[u8],
        lo: Option<(&[u8], bool)>,
        hi: Option<(&[u8], bool)>,
        mut f: impl FnMut(&[u8], &[u64]) -> bool,
    ) -> Result<()> {
        let hdr = Self::parse_header(blob)?;
        if hdr.subtype != LeafSubtype::FrontCodedGeneric {
            return Err(Error::InvalidOption("expected VBL1 FrontCodedGeneric subtype"));
        }
        if hdr.count == 0 {
            return Ok(());
        }
        let restarts = &blob[hdr.restarts_off..hdr.data_off];
        if restarts.len() < hdr.num_restarts * 4 {
            return Err(Error::Truncated);
        }
        let data = &blob[hdr.data_off..];

        let start_restart = if let Some((lo_k, _)) = lo {
            let (mut l, mut h) = (0usize, hdr.num_restarts);
            while l < h {
                let m = l + (h - l) / 2;
                let (rk, _) = Self::read_generic_restart(data, restarts, m)?;
                if rk < lo_k {
                    l = m + 1;
                } else {
                    h = m;
                }
            }
            l.saturating_sub(1)
        } else {
            0
        };

        let mut key_buf = Vec::with_capacity(64);
        let mut ctids_buf = Vec::with_capacity(16);
        for r_idx in start_restart..hdr.num_restarts {
            let (first_key, mut pos) = Self::read_generic_restart(data, restarts, r_idx)?;
            let group_len = (hdr.count - r_idx * hdr.restart_iv).min(hdr.restart_iv);
            for step in 0..group_len {
                if step == 0 {
                    key_buf.clear();
                    key_buf.extend_from_slice(first_key);
                } else {
                    let common = get_uleb64(data, &mut pos)? as usize;
                    let slen = get_uleb64(data, &mut pos)? as usize;
                    if common > key_buf.len() {
                        return Err(Error::InvalidFrame("VBL1 prefix exceeds previous key"));
                    }
                    key_buf.truncate(common);
                    let end = pos.checked_add(slen).ok_or(Error::SizeOverflow)?;
                    key_buf.extend_from_slice(data.get(pos..end).ok_or(Error::Truncated)?);
                    pos = end;
                }
                if let Some((hi_k, hi_inc)) = hi {
                    if if hi_inc {
                        key_buf.as_slice() > hi_k
                    } else {
                        key_buf.as_slice() >= hi_k
                    } {
                        return Ok(());
                    }
                }
                if let Some((lo_k, lo_inc)) = lo {
                    if if lo_inc {
                        key_buf.as_slice() < lo_k
                    } else {
                        key_buf.as_slice() <= lo_k
                    } {
                        let _ = Self::skip_ctids(data, &mut pos)?;
                        continue;
                    }
                }
                ctids_buf.clear();
                Self::read_ctids_into(data, &mut pos, &mut ctids_buf)?;
                if !f(&key_buf, &ctids_buf) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    pub fn decode_all_generic(blob: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u64>)>> {
        let hdr = Self::parse_header(blob)?;
        let mut out = Vec::with_capacity(hdr.count);
        Self::range_keys(blob, None, None, |k, ctids| {
            out.push((k.to_vec(), ctids.to_vec()));
            true
        })?;
        Ok(out)
    }
}
