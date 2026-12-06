//! `Int64Block` (`"VBI1"`): Self-contained directly-executable compressed `i64` column block.

use crate::checksum::crc32c;
use crate::{Error, Result};

use super::{
    bit_width_u64, get_uleb64, is_null_bit, null_word_64, pack_bits_u64, put_uleb64,
    read_bits_u64, tail_valid_mask, unpack_tile_u64, zigzag_decode_i64, zigzag_encode_i64,
};

pub const VBI1_MAGIC: &[u8; 4] = b"VBI1";
pub const VBI1_HEADER_LEN: usize = 32;
const PFOR_FRAME_ROWS: usize = 256;
const PFOR_FRAME_HDR_LEN: usize = 30;
const PFOR_MAX_EXC_PER_FRAME: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Int64Model {
    Constant = 0,
    Affine = 1,
    BitPacked = 2,
    PforDelta256 = 3,
}

impl Int64Model {
    #[inline]
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Constant),
            1 => Ok(Self::Affine),
            2 => Ok(Self::BitPacked),
            3 => Ok(Self::PforDelta256),
            _ => Err(Error::InvalidFrame("unknown VBI1 model")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Int64Header {
    pub model: Int64Model,
    pub bit_width: u8,
    pub row_count: u32,
    pub min_i64: i64,
    pub max_i64: i64,
    pub body_crc32c: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int64Cmp {
    Eq(i64),
    Ne(i64),
    Lt(i64),
    Le(i64),
    Gt(i64),
    Ge(i64),
    Between(i64, i64),
}

impl Int64Cmp {
    #[inline(always)]
    pub const fn matches(self, v: i64) -> bool {
        match self {
            Self::Eq(x) => v == x,
            Self::Ne(x) => v != x,
            Self::Lt(x) => v < x,
            Self::Le(x) => v <= x,
            Self::Gt(x) => v > x,
            Self::Ge(x) => v >= x,
            Self::Between(lo, hi) => v >= lo && v <= hi,
        }
    }

    #[inline(always)]
    pub const fn overlaps_range(self, min_v: i64, max_v: i64) -> bool {
        match self {
            Self::Eq(x) => x >= min_v && x <= max_v,
            Self::Ne(x) => !(min_v == x && max_v == x),
            Self::Lt(x) => min_v < x,
            Self::Le(x) => min_v <= x,
            Self::Gt(x) => max_v > x,
            Self::Ge(x) => max_v >= x,
            Self::Between(lo, hi) => lo <= hi && max_v >= lo && min_v <= hi,
        }
    }

    #[inline(always)]
    pub const fn fully_covered_by(self, min_v: i64, max_v: i64) -> bool {
        match self {
            Self::Eq(x) => min_v == x && max_v == x,
            Self::Ne(x) => max_v < x || min_v > x,
            Self::Lt(x) => max_v < x,
            Self::Le(x) => max_v <= x,
            Self::Gt(x) => min_v > x,
            Self::Ge(x) => min_v >= x,
            Self::Between(lo, hi) => lo <= min_v && max_v <= hi,
        }
    }
}

#[inline(always)]
fn matches_between_fast(v: i64, lo: i64, span: u64) -> bool {
    (v as u64).wrapping_sub(lo as u64) <= span
}

pub struct Int64Block;

impl Int64Block {
    /// Parse the 32-byte `VBI1` header in $O(1)$.
    #[inline]
    pub fn header(blob: &[u8]) -> Result<Int64Header> {
        if blob.len() < VBI1_HEADER_LEN {
            return Err(Error::Truncated);
        }
        if &blob[0..4] != VBI1_MAGIC {
            return Err(Error::InvalidFrame("bad VBI1 magic"));
        }
        let model = Int64Model::from_u8(blob[4])?;
        let bit_width = blob[5];
        if bit_width > 64 {
            return Err(Error::InvalidFrame("invalid VBI1 bit_width"));
        }
        let row_count = u32::from_le_bytes(blob[8..12].try_into().unwrap());
        let min_i64 = i64::from_le_bytes(blob[12..20].try_into().unwrap());
        let max_i64 = i64::from_le_bytes(blob[20..28].try_into().unwrap());
        let body_crc32c = u32::from_le_bytes(blob[28..32].try_into().unwrap());
        Ok(Int64Header {
            model,
            bit_width,
            row_count,
            min_i64,
            max_i64,
            body_crc32c,
        })
    }

    /// Verify the hardware CRC32C checksum over the body payload.
    pub fn verify_crc(blob: &[u8]) -> Result<()> {
        let hdr = Self::header(blob)?;
        let actual = crc32c(&blob[VBI1_HEADER_LEN..]);
        if actual != hdr.body_crc32c {
            return Err(Error::Checksum { block: 0 });
        }
        Ok(())
    }

    /// Auto-select the smallest directly-queryable model (`Constant`, `Affine`,
    /// `BitPacked`, or `PforDelta256`) and encode `vals`.
    pub fn encode(vals: &[i64]) -> Vec<u8> {
        let n = vals.len();
        if n == 0 {
            return Self::finish_encode(Int64Model::Constant, 0, 0, 0, 0, &[]);
        }
        let (mut min_v, mut max_v) = (vals[0], vals[0]);
        for &v in &vals[1..] {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if min_v == max_v {
            return Self::finish_encode(Int64Model::Constant, 0, n as u32, min_v, max_v, &[]);
        }

        // Check exact Affine arithmetic sequence (`vals[i] == first + i * step`).
        if let Some(step) = i64::try_from((vals[1] as i128) - (vals[0] as i128)).ok() {
            let first = vals[0] as i128;
            let step_128 = step as i128;
            let mut is_affine = true;
            for (i, &v) in vals.iter().enumerate().skip(2) {
                if first + (i as i128) * step_128 != (v as i128) {
                    is_affine = false;
                    break;
                }
            }
            if is_affine {
                let mut body = Vec::with_capacity(16);
                body.extend_from_slice(&vals[0].to_le_bytes());
                body.extend_from_slice(&step.to_le_bytes());
                return Self::finish_encode(
                    Int64Model::Affine,
                    0,
                    n as u32,
                    min_v,
                    max_v,
                    &body,
                );
            }
        }

        let span = (max_v as u64).wrapping_sub(min_v as u64);
        let bit_width = bit_width_u64(span).max(1);
        let packed_body_est = if bit_width == 64 {
            n * 8
        } else {
            (n * (bit_width as usize)).div_ceil(8) + 8
        };

        // Try PforDelta256 only when BitPacked uses >= 8 bits/row and PforDelta256 saves >= 12%.
        if n >= PFOR_FRAME_ROWS && bit_width >= 8 {
            let pfor_limit = (packed_body_est * 88) / 100;
            if let Some(pfor_body) = Self::try_encode_pfor256(vals, pfor_limit) {
                return Self::finish_encode(
                    Int64Model::PforDelta256,
                    0,
                    n as u32,
                    min_v,
                    max_v,
                    &pfor_body,
                );
            }
        }

        let mut packed_body = Vec::with_capacity(packed_body_est);
        pack_bits_u64(
            vals.iter().map(|&v| (v as u64).wrapping_sub(min_v as u64)),
            bit_width,
            &mut packed_body,
        );
        Self::finish_encode(
            Int64Model::BitPacked,
            bit_width,
            n as u32,
            min_v,
            max_v,
            &packed_body,
        )
    }

    fn finish_encode(
        model: Int64Model,
        bit_width: u8,
        row_count: u32,
        min_i64: i64,
        max_i64: i64,
        body: &[u8],
    ) -> Vec<u8> {
        let crc = crc32c(body);
        let mut out = Vec::with_capacity(VBI1_HEADER_LEN + body.len());
        out.extend_from_slice(VBI1_MAGIC);
        out.push(model as u8);
        out.push(bit_width);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&row_count.to_le_bytes());
        out.extend_from_slice(&min_i64.to_le_bytes());
        out.extend_from_slice(&max_i64.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    fn try_encode_pfor256(vals: &[i64], max_body_len: usize) -> Option<Vec<u8>> {
        let num_frames = vals.len().div_ceil(PFOR_FRAME_ROWS);
        let dir_bytes = 4 + num_frames * PFOR_FRAME_HDR_LEN;
        if dir_bytes >= max_body_len {
            return None;
        }
        let mut body_stream = Vec::with_capacity(max_body_len.saturating_sub(dir_bytes));
        let mut frame_hdrs = Vec::with_capacity(num_frames);
        let mut zz_deltas = [0u64; PFOR_FRAME_ROWS];

        for frame in vals.chunks(PFOR_FRAME_ROWS) {
            let fn_rows = frame.len();
            let first = frame[0];
            let (mut fmin, mut fmax) = (first, first);
            let mut max_zz = 0u64;
            let mut hist = [0u16; 65];
            let steps = fn_rows.saturating_sub(1);

            for k in 0..steps {
                let d128 = (frame[k + 1] as i128) - (frame[k] as i128);
                let d = i64::try_from(d128).ok()?;
                let zz = zigzag_encode_i64(d);
                zz_deltas[k] = zz;
                if zz > max_zz {
                    max_zz = zz;
                }
                let w = bit_width_u64(zz) as usize;
                hist[w] += 1;
                let v = frame[k + 1];
                if v < fmin {
                    fmin = v;
                }
                if v > fmax {
                    fmax = v;
                }
            }

            let max_w = bit_width_u64(max_zz).min(63);
            let mut best_bw = max_w;
            let mut best_est = if max_w == 0 {
                0usize
            } else {
                (steps * (max_w as usize)).div_ceil(8) + 8
            };
            let mut exc_cnt = 0usize;
            for bw in (0..max_w).rev() {
                exc_cnt += hist[(bw + 1) as usize] as usize;
                if exc_cnt > PFOR_MAX_EXC_PER_FRAME {
                    break;
                }
                if exc_cnt == 0 {
                    continue;
                }
                let base_bytes = if bw == 0 {
                    0
                } else {
                    (steps * (bw as usize)).div_ceil(8) + 8
                };
                // Conservative estimate: 1B idx + ~3B average uleb64 per outlier.
                let est = base_bytes + exc_cnt * 4;
                if est < best_est {
                    best_est = est;
                    best_bw = bw;
                }
            }

            let mut frame_exc = 0usize;
            if best_bw < max_w {
                let thresh = if best_bw == 0 {
                    0
                } else {
                    (1u64 << best_bw) - 1
                };
                for k in 0..steps {
                    if zz_deltas[k] > thresh {
                        frame_exc += 1;
                    }
                }
            }

            let body_off = u32::try_from(body_stream.len()).ok()?;
            let thresh = if best_bw == 0 {
                0
            } else {
                (1u64 << best_bw) - 1
            };
            if best_bw > 0 && steps > 0 {
                pack_bits_u64(
                    zz_deltas[..steps]
                        .iter()
                        .map(|&z| if z > thresh { 0 } else { z }),
                    best_bw,
                    &mut body_stream,
                );
            }
            if frame_exc > 0 {
                for (k, &z) in zz_deltas[..steps].iter().enumerate() {
                    if z > thresh {
                        body_stream.push(k as u8);
                        put_uleb64(&mut body_stream, z);
                    }
                }
            }
            if dir_bytes + body_stream.len() >= max_body_len {
                return None;
            }
            frame_hdrs.push((first, fmin, fmax, body_off, best_bw, frame_exc as u8));
        }

        let mut out = Vec::with_capacity(dir_bytes + body_stream.len());
        out.extend_from_slice(&(num_frames as u32).to_le_bytes());
        for (first, fmin, fmax, body_off, bw, exc) in frame_hdrs {
            out.extend_from_slice(&first.to_le_bytes());
            out.extend_from_slice(&fmin.to_le_bytes());
            out.extend_from_slice(&fmax.to_le_bytes());
            out.extend_from_slice(&body_off.to_le_bytes());
            out.push(bw);
            out.push(exc);
        }
        out.extend_from_slice(&body_stream);
        Some(out)
    }

    #[inline]
    fn decode_pfor_frame(
        body: &[u8],
        num_frames: usize,
        frame_idx: usize,
        total_rows: usize,
        out_buf: &mut [i64; PFOR_FRAME_ROWS],
    ) -> Result<(usize, i64, i64)> {
        let hdr_off = 4 + frame_idx * PFOR_FRAME_HDR_LEN;
        let hdr = body.get(hdr_off..hdr_off + PFOR_FRAME_HDR_LEN).ok_or(Error::Truncated)?;
        let first = i64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let fmin = i64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let fmax = i64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let body_off = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;
        let bw = hdr[28];
        let exc_count = hdr[29] as usize;
        if bw > 63 {
            return Err(Error::InvalidFrame("bad VBI1 PforDelta256 bit width"));
        }

        let start_row = frame_idx * PFOR_FRAME_ROWS;
        let frame_rows = (total_rows - start_row).min(PFOR_FRAME_ROWS);
        if bw == 0 && exc_count == 0 {
            out_buf[..frame_rows].fill(first);
            return Ok((frame_rows, fmin, fmax));
        }
        let steps = frame_rows.saturating_sub(1);
        let stream_base = 4 + num_frames * PFOR_FRAME_HDR_LEN;
        let frame_end = if frame_idx + 1 < num_frames {
            let next_off = hdr_off + PFOR_FRAME_HDR_LEN;
            let next_hdr = body.get(next_off..next_off + PFOR_FRAME_HDR_LEN).ok_or(Error::Truncated)?;
            stream_base + (u32::from_le_bytes(next_hdr[24..28].try_into().unwrap()) as usize)
        } else {
            body.len()
        };
        let frame_bytes = body.get(stream_base + body_off..frame_end).ok_or(Error::Truncated)?;

        let base_bytes = if bw == 0 || steps == 0 {
            0
        } else {
            (steps * (bw as usize)).div_ceil(8) + 8
        };
        let mut zz_buf = [0u64; PFOR_FRAME_ROWS];
        if bw > 0 && steps > 0 {
            let bit_slice = frame_bytes.get(..base_bytes).ok_or(Error::Truncated)?;
            unpack_tile_u64(bit_slice, 0, steps, bw, &mut zz_buf)?;
        }
        if exc_count > 0 {
            let mut pos = base_bytes;
            for _ in 0..exc_count {
                let k = *frame_bytes.get(pos).ok_or(Error::Truncated)? as usize;
                pos += 1;
                if k >= steps {
                    return Err(Error::InvalidFrame("VBI1 PforDelta256 exception out of range"));
                }
                zz_buf[k] = get_uleb64(frame_bytes, &mut pos)?;
            }
        }

        out_buf[0] = first;
        let mut cur = first;
        for (dst, &zz) in out_buf[1..frame_rows].iter_mut().zip(&zz_buf[..steps]) {
            cur = cur.wrapping_add(zigzag_decode_i64(zz));
            *dst = cur;
        }
        Ok((frame_rows, fmin, fmax))
    }

    /// $O(1)$ random cell read directly from compressed `blob` without decoding the column!
    #[inline]
    pub fn get(blob: &[u8], row: usize) -> Result<i64> {
        let hdr = Self::header(blob)?;
        if row >= hdr.row_count as usize {
            return Err(Error::InvalidOption("row index out of bounds"));
        }
        let body = &blob[VBI1_HEADER_LEN..];
        match hdr.model {
            Int64Model::Constant => Ok(hdr.min_i64),
            Int64Model::Affine => {
                if body.len() < 16 {
                    return Err(Error::Truncated);
                }
                let first = i64::from_le_bytes(body[0..8].try_into().unwrap());
                let step = i64::from_le_bytes(body[8..16].try_into().unwrap());
                Ok(first.wrapping_add((row as i64).wrapping_mul(step)))
            }
            Int64Model::BitPacked => {
                let off = read_bits_u64(body, row, hdr.bit_width)?;
                Ok((hdr.min_i64 as u64).wrapping_add(off) as i64)
            }
            Int64Model::PforDelta256 => {
                if body.len() < 4 {
                    return Err(Error::Truncated);
                }
                let num_frames = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                let frame_idx = row / PFOR_FRAME_ROWS;
                let local = row % PFOR_FRAME_ROWS;
                if frame_idx >= num_frames {
                    return Err(Error::InvalidFrame("VBI1 frame out of range"));
                }
                let mut frame_vals = [0i64; PFOR_FRAME_ROWS];
                Self::decode_pfor_frame(
                    body,
                    num_frames,
                    frame_idx,
                    hdr.row_count as usize,
                    &mut frame_vals,
                )?;
                Ok(frame_vals[local])
            }
        }
    }

    /// Directly read header `(min_i64, max_i64, non_null_count)` when `null_bitmap` is absent ($O(1)$),
    /// or scan only non-null rows otherwise.
    pub fn min_max(blob: &[u8], null_bitmap: Option<&[u8]>) -> Result<Option<(i64, i64, u64)>> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        if n == 0 {
            return Ok(None);
        }
        if null_bitmap.is_none() {
            return Ok(Some((hdr.min_i64, hdr.max_i64, n as u64)));
        }
        let mut lo: Option<i64> = None;
        let mut hi: Option<i64> = None;
        let mut cnt = 0u64;
        Self::scan_tiles_256(blob, |base_row, vals| {
            for (i, &v) in vals.iter().enumerate() {
                if !is_null_bit(null_bitmap, base_row + i) {
                    lo = Some(lo.map_or(v, |m| m.min(v)));
                    hi = Some(hi.map_or(v, |m| m.max(v)));
                    cnt += 1;
                }
            }
        })?;
        Ok(match (lo, hi) {
            (Some(a), Some(b)) => Some((a, b, cnt)),
            _ => None,
        })
    }

    /// Compute exact `(sum_i128, non_null_count)` directly from compressed bytes:
    /// - $O(1)$ closed-form for `Constant` and `Affine` (when non-null).
    /// - Stack-tiled 256-row SIMD-friendly unpack + accumulate for `BitPacked` / `PforDelta256`.
    pub fn sum_i128(blob: &[u8], null_bitmap: Option<&[u8]>) -> Result<(i128, u64)> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        if n == 0 {
            return Ok((0, 0));
        }
        let body = &blob[VBI1_HEADER_LEN..];
        if null_bitmap.is_none() {
            match hdr.model {
                Int64Model::Constant => {
                    return Ok(((hdr.min_i64 as i128) * (n as i128), n as u64));
                }
                Int64Model::Affine => {
                    if body.len() < 16 {
                        return Err(Error::Truncated);
                    }
                    let first = i64::from_le_bytes(body[0..8].try_into().unwrap()) as i128;
                    let step = i64::from_le_bytes(body[8..16].try_into().unwrap()) as i128;
                    let n128 = n as i128;
                    let sum = n128 * first + step * ((n128 * (n128 - 1)) / 2);
                    return Ok((sum, n as u64));
                }
                Int64Model::BitPacked => {
                    let mut tile = [0u64; PFOR_FRAME_ROWS];
                    let mut offset_sum = 0i128;
                    let mut start = 0usize;
                    while start < n {
                        let cnt = (n - start).min(PFOR_FRAME_ROWS);
                        unpack_tile_u64(body, start, cnt, hdr.bit_width, &mut tile)?;
                        let mut tile_acc = 0u128;
                        for &u in &tile[..cnt] {
                            tile_acc += u as u128;
                        }
                        offset_sum += tile_acc as i128;
                        start += cnt;
                    }
                    let total = (n as i128) * (hdr.min_i64 as i128) + offset_sum;
                    return Ok((total, n as u64));
                }
                Int64Model::PforDelta256 => {}
            }
        }
        let mut sum = 0i128;
        let mut count = 0u64;
        Self::scan_tiles_256(blob, |base_row, vals| {
            if let Some(nb) = null_bitmap {
                for (i, &v) in vals.iter().enumerate() {
                    if !is_null_bit(Some(nb), base_row + i) {
                        sum += v as i128;
                        count += 1;
                    }
                }
            } else {
                let mut acc = 0i128;
                for &v in vals {
                    acc += v as i128;
                }
                sum += acc;
                count += vals.len() as u64;
            }
        })?;
        Ok((sum, count))
    }

    /// Stream decompressed values in 256-row stack tiles (`0` heap allocations).
    pub fn scan_tiles_256(blob: &[u8], mut f: impl FnMut(usize, &[i64])) -> Result<()> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        if n == 0 {
            return Ok(());
        }
        let body = &blob[VBI1_HEADER_LEN..];
        let mut vals_buf = [0i64; PFOR_FRAME_ROWS];
        match hdr.model {
            Int64Model::Constant => {
                vals_buf.fill(hdr.min_i64);
                let mut start = 0usize;
                while start < n {
                    let cnt = (n - start).min(PFOR_FRAME_ROWS);
                    f(start, &vals_buf[..cnt]);
                    start += cnt;
                }
            }
            Int64Model::Affine => {
                if body.len() < 16 {
                    return Err(Error::Truncated);
                }
                let first = i64::from_le_bytes(body[0..8].try_into().unwrap());
                let step = i64::from_le_bytes(body[8..16].try_into().unwrap());
                let mut start = 0usize;
                let mut cur = first;
                while start < n {
                    let cnt = (n - start).min(PFOR_FRAME_ROWS);
                    for slot in &mut vals_buf[..cnt] {
                        *slot = cur;
                        cur = cur.wrapping_add(step);
                    }
                    f(start, &vals_buf[..cnt]);
                    start += cnt;
                }
            }
            Int64Model::BitPacked => {
                let mut u_buf = [0u64; PFOR_FRAME_ROWS];
                let min_u = hdr.min_i64 as u64;
                let mut start = 0usize;
                while start < n {
                    let cnt = (n - start).min(PFOR_FRAME_ROWS);
                    unpack_tile_u64(body, start, cnt, hdr.bit_width, &mut u_buf)?;
                    for i in 0..cnt {
                        vals_buf[i] = min_u.wrapping_add(u_buf[i]) as i64;
                    }
                    f(start, &vals_buf[..cnt]);
                    start += cnt;
                }
            }
            Int64Model::PforDelta256 => {
                if body.len() < 4 {
                    return Err(Error::Truncated);
                }
                let num_frames = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                let mut expected_frames = n.div_ceil(PFOR_FRAME_ROWS);
                if num_frames != expected_frames {
                    expected_frames = num_frames;
                }
                for frame_idx in 0..expected_frames {
                    let (cnt, _, _) =
                        Self::decode_pfor_frame(body, num_frames, frame_idx, n, &mut vals_buf)?;
                    f(frame_idx * PFOR_FRAME_ROWS, &vals_buf[..cnt]);
                }
            }
        }
        Ok(())
    }

    /// Evaluate a numeric predicate directly on compressed bytes, appending matching
    /// 0-based row indices into `out`.
    pub fn filter_indices(
        blob: &[u8],
        cmp: Int64Cmp,
        null_bitmap: Option<&[u8]>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        if n == 0 || !cmp.overlaps_range(hdr.min_i64, hdr.max_i64) {
            return Ok(());
        }
        if cmp.fully_covered_by(hdr.min_i64, hdr.max_i64) {
            if let Some(nb) = null_bitmap {
                for r in 0..n {
                    if !is_null_bit(Some(nb), r) {
                        out.push(r as u32);
                    }
                }
            } else {
                out.extend(0..n as u32);
            }
            return Ok(());
        }
        let body = &blob[VBI1_HEADER_LEN..];
        match hdr.model {
            Int64Model::Constant => {
                // Already handled by `overlaps_range` + `fully_covered_by` above!
                Ok(())
            }
            Int64Model::Affine => {
                if body.len() < 16 {
                    return Err(Error::Truncated);
                }
                let first = i64::from_le_bytes(body[0..8].try_into().unwrap());
                let step = i64::from_le_bytes(body[8..16].try_into().unwrap());
                // O(1) closed-form interval for positive or negative step when monotonic.
                if let Int64Cmp::Eq(target) = cmp {
                    if step == 0 {
                        if first == target {
                            for r in 0..n {
                                if !is_null_bit(null_bitmap, r) {
                                    out.push(r as u32);
                                }
                            }
                        }
                        return Ok(());
                    }
                    let diff = (target as i128) - (first as i128);
                    let s128 = step as i128;
                    if diff % s128 == 0 {
                        let idx = diff / s128;
                        if idx >= 0 && idx < n as i128 {
                            let r = idx as usize;
                            if !is_null_bit(null_bitmap, r) {
                                out.push(r as u32);
                            }
                        }
                    }
                    return Ok(());
                }
                for r in 0..n {
                    if is_null_bit(null_bitmap, r) {
                        continue;
                    }
                    let v = first.wrapping_add((r as i64).wrapping_mul(step));
                    if cmp.matches(v) {
                        out.push(r as u32);
                    }
                }
                Ok(())
            }
            Int64Model::BitPacked => {
                // Compare shifted unsigned values directly inside `[0..=span]`.
                let min_v = hdr.min_i64;
                let max_u = (hdr.max_i64 as u64).wrapping_sub(min_v as u64);
                let mut u_buf = [0u64; PFOR_FRAME_ROWS];
                let mut start = 0usize;
                // Convert comparisons against `v` into unsigned checks on `u = v - min_v`.
                let shifted_eq = |x: i64| -> Option<u64> {
                    let u = (x as u64).wrapping_sub(min_v as u64);
                    if x >= min_v && x <= hdr.max_i64 {
                        Some(u)
                    } else {
                        None
                    }
                };
                while start < n {
                    let cnt = (n - start).min(PFOR_FRAME_ROWS);
                    unpack_tile_u64(body, start, cnt, hdr.bit_width, &mut u_buf)?;
                    match cmp {
                        Int64Cmp::Eq(x) => {
                            if let Some(tx) = shifted_eq(x) {
                                for i in 0..cnt {
                                    if u_buf[i] == tx && !is_null_bit(null_bitmap, start + i) {
                                        out.push((start + i) as u32);
                                    }
                                }
                            }
                        }
                        Int64Cmp::Between(lo, hi) => {
                            let u_lo = if lo <= min_v {
                                0u64
                            } else {
                                (lo as u64).wrapping_sub(min_v as u64).min(max_u)
                            };
                            let u_hi = if hi >= hdr.max_i64 {
                                max_u
                            } else {
                                (hi as u64).wrapping_sub(min_v as u64)
                            };
                            for i in 0..cnt {
                                let u = u_buf[i];
                                if u >= u_lo && u <= u_hi && !is_null_bit(null_bitmap, start + i) {
                                    out.push((start + i) as u32);
                                }
                            }
                        }
                        _ => {
                            for i in 0..cnt {
                                let v = (min_v as u64).wrapping_add(u_buf[i]) as i64;
                                if cmp.matches(v) && !is_null_bit(null_bitmap, start + i) {
                                    out.push((start + i) as u32);
                                }
                            }
                        }
                    }
                    start += cnt;
                }
                Ok(())
            }
            Int64Model::PforDelta256 => {
                if body.len() < 4 {
                    return Err(Error::Truncated);
                }
                let num_frames = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                let mut frame_vals = [0i64; PFOR_FRAME_ROWS];
                for frame_idx in 0..num_frames {
                    let hdr_off = 4 + frame_idx * PFOR_FRAME_HDR_LEN;
                    let fhdr = body
                        .get(hdr_off..hdr_off + PFOR_FRAME_HDR_LEN)
                        .ok_or(Error::Truncated)?;
                    let fmin = i64::from_le_bytes(fhdr[8..16].try_into().unwrap());
                    let fmax = i64::from_le_bytes(fhdr[16..24].try_into().unwrap());
                    let base_row = frame_idx * PFOR_FRAME_ROWS;
                    let cnt = (n - base_row).min(PFOR_FRAME_ROWS);
                    if !cmp.overlaps_range(fmin, fmax) {
                        continue;
                    }
                    if cmp.fully_covered_by(fmin, fmax) {
                        for i in 0..cnt {
                            if !is_null_bit(null_bitmap, base_row + i) {
                                out.push((base_row + i) as u32);
                            }
                        }
                        continue;
                    }
                    Self::decode_pfor_frame(body, num_frames, frame_idx, n, &mut frame_vals)?;
                    for i in 0..cnt {
                        if cmp.matches(frame_vals[i]) && !is_null_bit(null_bitmap, base_row + i) {
                            out.push((base_row + i) as u32);
                        }
                    }
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn write_all_valid_mask(
        n: usize,
        null_bitmap: Option<&[u8]>,
        mask: &mut [u64],
        intersect: bool,
    ) -> bool {
        let words = n.div_ceil(64);
        let mut any = 0u64;
        for w in 0..words {
            let rem = (n - w * 64).min(64);
            let word = tail_valid_mask(rem) & !null_word_64(null_bitmap, w);
            if intersect {
                mask[w] &= word;
            } else {
                mask[w] = word;
            }
            any |= mask[w];
        }
        any != 0
    }

    /// Evaluate a numeric predicate directly on compressed bytes into a 64-bit word bitmask
    /// (`words = row_count.div_ceil(64)`). When `intersect == true`, skips words/frames whose
    /// bits are already all zero and ANDs matching bits into `mask`. Returns `true` if any bit matches.
    pub fn filter_mask(
        blob: &[u8],
        cmp: Int64Cmp,
        null_bitmap: Option<&[u8]>,
        mask: &mut [u64],
        intersect: bool,
    ) -> Result<bool> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        let words = n.div_ceil(64);
        if mask.len() < words {
            return Err(Error::InvalidOption("mask slice shorter than VBI1 words"));
        }
        if n == 0 || !cmp.overlaps_range(hdr.min_i64, hdr.max_i64) {
            mask[..words].fill(0);
            return Ok(false);
        }
        if cmp.fully_covered_by(hdr.min_i64, hdr.max_i64) {
            return Ok(Self::write_all_valid_mask(n, null_bitmap, mask, intersect));
        }

        let body = &blob[VBI1_HEADER_LEN..];
        match hdr.model {
            Int64Model::Constant => Ok(false),
            Int64Model::Affine => {
                if body.len() < 16 {
                    return Err(Error::Truncated);
                }
                let first = i64::from_le_bytes(body[0..8].try_into().unwrap());
                let step = i64::from_le_bytes(body[8..16].try_into().unwrap());
                if let Int64Cmp::Eq(target) = cmp {
                    let mut hit_row = None;
                    if step == 0 {
                        if first == target {
                            return Ok(Self::write_all_valid_mask(n, null_bitmap, mask, intersect));
                        }
                    } else {
                        let diff = (target as i128) - (first as i128);
                        let s128 = step as i128;
                        if diff % s128 == 0 {
                            let idx = diff / s128;
                            if idx >= 0 && idx < n as i128 {
                                let r = idx as usize;
                                if !is_null_bit(null_bitmap, r) {
                                    hit_row = Some(r);
                                }
                            }
                        }
                    }
                    let mut matched = false;
                    if let Some(r) = hit_row {
                        let hw = r >> 6;
                        let bit = 1u64 << (r & 63);
                        let keep = !intersect || (mask[hw] & bit) != 0;
                        mask[..words].fill(0);
                        if keep {
                            mask[hw] = bit;
                            matched = true;
                        }
                    } else {
                        mask[..words].fill(0);
                    }
                    return Ok(matched);
                }
                let mut any = 0u64;
                for w in 0..words {
                    if intersect && mask[w] == 0 {
                        continue;
                    }
                    let base = w * 64;
                    let cnt = (n - base).min(64);
                    let mut word = 0u64;
                    for b in 0..cnt {
                        let v = first.wrapping_add(((base + b) as i64).wrapping_mul(step));
                        word |= u64::from(cmp.matches(v)) << b;
                    }
                    word &= !null_word_64(null_bitmap, w) & tail_valid_mask(cnt);
                    if intersect {
                        mask[w] &= word;
                    } else {
                        mask[w] = word;
                    }
                    any |= mask[w];
                }
                Ok(any != 0)
            }
            Int64Model::BitPacked => {
                let min_v = hdr.min_i64;
                let max_u = (hdr.max_i64 as u64).wrapping_sub(min_v as u64);
                let mut u_buf = [0u64; PFOR_FRAME_ROWS];
                let mut any = 0u64;
                for w in 0..words {
                    if intersect && mask[w] == 0 {
                        continue;
                    }
                    let base = w * 64;
                    let cnt = (n - base).min(64);
                    unpack_tile_u64(body, base, cnt, hdr.bit_width, &mut u_buf)?;
                    let mut word = 0u64;
                    match cmp {
                        Int64Cmp::Eq(x) => {
                            if x >= min_v && x <= hdr.max_i64 {
                                let tx = (x as u64).wrapping_sub(min_v as u64);
                                for b in 0..cnt {
                                    word |= u64::from(u_buf[b] == tx) << b;
                                }
                            }
                        }
                        Int64Cmp::Between(lo, hi) => {
                            if lo <= hi {
                                let u_lo = if lo <= min_v {
                                    0u64
                                } else {
                                    (lo as u64).wrapping_sub(min_v as u64)
                                };
                                let u_hi = if hi >= hdr.max_i64 {
                                    max_u
                                } else {
                                    (hi as u64).wrapping_sub(min_v as u64)
                                };
                                if u_lo <= u_hi {
                                    let span = u_hi - u_lo;
                                    for b in 0..cnt {
                                        word |= u64::from(u_buf[b].wrapping_sub(u_lo) <= span) << b;
                                    }
                                }
                            }
                        }
                        _ => {
                            for b in 0..cnt {
                                let v = (min_v as u64).wrapping_add(u_buf[b]) as i64;
                                word |= u64::from(cmp.matches(v)) << b;
                            }
                        }
                    }
                    word &= !null_word_64(null_bitmap, w) & tail_valid_mask(cnt);
                    if intersect {
                        mask[w] &= word;
                    } else {
                        mask[w] = word;
                    }
                    any |= mask[w];
                }
                Ok(any != 0)
            }
            Int64Model::PforDelta256 => {
                if body.len() < 4 {
                    return Err(Error::Truncated);
                }
                let num_frames = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                let mut frame_vals = [0i64; PFOR_FRAME_ROWS];
                let mut any = 0u64;
                for frame_idx in 0..num_frames {
                    let w0 = frame_idx * 4;
                    if w0 >= words {
                        break;
                    }
                    let w_end = (w0 + 4).min(words);
                    if intersect && mask[w0..w_end].iter().all(|&x| x == 0) {
                        continue;
                    }
                    let hdr_off = 4 + frame_idx * PFOR_FRAME_HDR_LEN;
                    let fhdr = body
                        .get(hdr_off..hdr_off + PFOR_FRAME_HDR_LEN)
                        .ok_or(Error::Truncated)?;
                    let fmin = i64::from_le_bytes(fhdr[8..16].try_into().unwrap());
                    let fmax = i64::from_le_bytes(fhdr[16..24].try_into().unwrap());
                    if !cmp.overlaps_range(fmin, fmax) {
                        mask[w0..w_end].fill(0);
                        continue;
                    }
                    if cmp.fully_covered_by(fmin, fmax) {
                        for w in w0..w_end {
                            let rem = (n - w * 64).min(64);
                            let word = tail_valid_mask(rem) & !null_word_64(null_bitmap, w);
                            if intersect {
                                mask[w] &= word;
                            } else {
                                mask[w] = word;
                            }
                            any |= mask[w];
                        }
                        continue;
                    }
                    let (frame_rows, _, _) =
                        Self::decode_pfor_frame(body, num_frames, frame_idx, n, &mut frame_vals)?;
                    for k in 0..(w_end - w0) {
                        let w = w0 + k;
                        if intersect && mask[w] == 0 {
                            continue;
                        }
                        let local_base = k * 64;
                        let cnt = (frame_rows - local_base).min(64);
                        let slice = &frame_vals[local_base..local_base + cnt];
                        let mut word = 0u64;
                        match cmp {
                            Int64Cmp::Between(lo, hi) if lo <= hi => {
                                let span = (hi as u64).wrapping_sub(lo as u64);
                                for (b, &v) in slice.iter().enumerate() {
                                    word |= u64::from(matches_between_fast(v, lo, span)) << b;
                                }
                            }
                            _ => {
                                for (b, &v) in slice.iter().enumerate() {
                                    word |= u64::from(cmp.matches(v)) << b;
                                }
                            }
                        }
                        word &= !null_word_64(null_bitmap, w) & tail_valid_mask(cnt);
                        if intersect {
                            mask[w] &= word;
                        } else {
                            mask[w] = word;
                        }
                        any |= mask[w];
                    }
                }
                Ok(any != 0)
            }
        }
    }

    /// Visit every non-null row `(row_idx, value)` whose bit is set in `mask[..row_count.div_ceil(64)]`.
    /// Each `PforDelta256` frame is decoded at most ONCE (and skipped completely if all 4 mask words are 0).
    pub fn for_each_masked(
        blob: &[u8],
        null_bitmap: Option<&[u8]>,
        mask: &[u64],
        mut f: impl FnMut(usize, i64),
    ) -> Result<()> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        let words = n.div_ceil(64);
        if n == 0 {
            return Ok(());
        }
        if mask.len() < words {
            return Err(Error::InvalidOption("mask slice shorter than VBI1 words"));
        }
        let body = &blob[VBI1_HEADER_LEN..];
        match hdr.model {
            Int64Model::Constant => {
                let c = hdr.min_i64;
                for w in 0..words {
                    let rem = (n - w * 64).min(64);
                    let mut m = mask[w] & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                    let base = w * 64;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        f(base + b, c);
                        m &= m - 1;
                    }
                }
            }
            Int64Model::Affine => {
                if body.len() < 16 {
                    return Err(Error::Truncated);
                }
                let first = i64::from_le_bytes(body[0..8].try_into().unwrap());
                let step = i64::from_le_bytes(body[8..16].try_into().unwrap());
                for w in 0..words {
                    let rem = (n - w * 64).min(64);
                    let mut m = mask[w] & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                    let base = w * 64;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        let r = base + b;
                        f(r, first.wrapping_add((r as i64).wrapping_mul(step)));
                        m &= m - 1;
                    }
                }
            }
            Int64Model::BitPacked => {
                let min_u = hdr.min_i64 as u64;
                let mut u_buf = [0u64; PFOR_FRAME_ROWS];
                for w in 0..words {
                    let rem = (n - w * 64).min(64);
                    let mut m = mask[w] & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                    if m == 0 {
                        continue;
                    }
                    let base = w * 64;
                    if m.count_ones() <= 16 {
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            let r = base + b;
                            let off = read_bits_u64(body, r, hdr.bit_width)?;
                            f(r, min_u.wrapping_add(off) as i64);
                            m &= m - 1;
                        }
                    } else {
                        unpack_tile_u64(body, base, rem, hdr.bit_width, &mut u_buf)?;
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            f(base + b, min_u.wrapping_add(u_buf[b]) as i64);
                            m &= m - 1;
                        }
                    }
                }
            }
            Int64Model::PforDelta256 => {
                if body.len() < 4 {
                    return Err(Error::Truncated);
                }
                let num_frames = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                let mut frame_vals = [0i64; PFOR_FRAME_ROWS];
                for frame_idx in 0..num_frames {
                    let w0 = frame_idx * 4;
                    if w0 >= words {
                        break;
                    }
                    let w_end = (w0 + 4).min(words);
                    let mut mw = [0u64; 4];
                    let mut any = 0u64;
                    for k in 0..(w_end - w0) {
                        let w = w0 + k;
                        let rem = (n - w * 64).min(64);
                        let active = mask[w] & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                        mw[k] = active;
                        any |= active;
                    }
                    if any == 0 {
                        continue;
                    }
                    Self::decode_pfor_frame(body, num_frames, frame_idx, n, &mut frame_vals)?;
                    let frame_base = frame_idx * PFOR_FRAME_ROWS;
                    for k in 0..(w_end - w0) {
                        let mut m = mw[k];
                        let base = frame_base + k * 64;
                        let local_base = k * 64;
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            f(base + b, frame_vals[local_base + b]);
                            m &= m - 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Compute exact `(sum, non_null_count, Option<(min, max)>)` for rows whose bit is set in `mask`.
    pub fn agg_masked(
        blob: &[u8],
        null_bitmap: Option<&[u8]>,
        mask: &[u64],
    ) -> Result<(i128, u64, Option<(i64, i64)>)> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        let words = n.div_ceil(64);
        if n == 0 {
            return Ok((0, 0, None));
        }
        if mask.len() < words {
            return Err(Error::InvalidOption("mask slice shorter than VBI1 words"));
        }
        if hdr.model == Int64Model::Constant {
            let mut cnt = 0u64;
            for w in 0..words {
                let rem = (n - w * 64).min(64);
                let active = mask[w] & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                cnt += u64::from(active.count_ones());
            }
            if cnt == 0 {
                return Ok((0, 0, None));
            }
            let v = hdr.min_i64;
            return Ok(((v as i128) * (cnt as i128), cnt, Some((v, v))));
        }

        let mut sum = 0i128;
        let mut cnt = 0u64;
        let mut min_v = i64::MAX;
        let mut max_v = i64::MIN;
        Self::for_each_masked(blob, null_bitmap, mask, |_, v| {
            sum += v as i128;
            cnt += 1;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        })?;
        Ok((sum, cnt, (cnt > 0).then_some((min_v, max_v))))
    }

    /// Single-pass fused filter + `(sum, non_null_count, Option<(min, max)>)` over compressed bytes.
    /// When `mask` is `Some(m)`, evaluates only non-null rows with bit set in `m`, decoding each
    /// matching `PforDelta256` frame ONCE and immediately folding matching rows in L1 cache.
    pub fn filter_and_agg_masked(
        blob: &[u8],
        cmp: Int64Cmp,
        null_bitmap: Option<&[u8]>,
        mask: Option<&[u64]>,
    ) -> Result<(i128, u64, Option<(i64, i64)>)> {
        let hdr = Self::header(blob)?;
        let n = hdr.row_count as usize;
        let words = n.div_ceil(64);
        if let Some(m) = mask {
            if m.len() < words {
                return Err(Error::InvalidOption("mask slice shorter than VBI1 words"));
            }
        }
        if n == 0 || !cmp.overlaps_range(hdr.min_i64, hdr.max_i64) {
            return Ok((0, 0, None));
        }
        if cmp.fully_covered_by(hdr.min_i64, hdr.max_i64) {
            if let Some(m) = mask {
                return Self::agg_masked(blob, null_bitmap, m);
            }
            let (sum, count) = Self::sum_i128(blob, null_bitmap)?;
            if count == 0 {
                return Ok((0, 0, None));
            }
            let mm = Self::min_max(blob, null_bitmap)?.map(|(lo, hi, _)| (lo, hi));
            return Ok((sum, count, mm));
        }

        let body = &blob[VBI1_HEADER_LEN..];
        let mut sum = 0i128;
        let mut cnt = 0u64;
        let mut min_v = i64::MAX;
        let mut max_v = i64::MIN;

        match hdr.model {
            Int64Model::Constant => return Ok((0, 0, None)),
            Int64Model::Affine => {
                if body.len() < 16 {
                    return Err(Error::Truncated);
                }
                let first = i64::from_le_bytes(body[0..8].try_into().unwrap());
                let step = i64::from_le_bytes(body[8..16].try_into().unwrap());
                if let Int64Cmp::Eq(target) = cmp {
                    if step == 0 {
                        if first == target {
                            let mut active_cnt = 0u64;
                            for w in 0..words {
                                let rem = (n - w * 64).min(64);
                                let base_m = mask.map_or(u64::MAX, |m| m[w]);
                                let active =
                                    base_m & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                                active_cnt += u64::from(active.count_ones());
                            }
                            if active_cnt > 0 {
                                return Ok((
                                    (first as i128) * (active_cnt as i128),
                                    active_cnt,
                                    Some((first, first)),
                                ));
                            }
                        }
                        return Ok((0, 0, None));
                    }
                    let diff = (target as i128) - (first as i128);
                    let s128 = step as i128;
                    if diff % s128 == 0 {
                        let idx = diff / s128;
                        if idx >= 0 && idx < n as i128 {
                            let r = idx as usize;
                            let mask_ok = mask.is_none_or(|m| ((m[r >> 6] >> (r & 63)) & 1) != 0);
                            if mask_ok && !is_null_bit(null_bitmap, r) {
                                return Ok((target as i128, 1, Some((target, target))));
                            }
                        }
                    }
                    return Ok((0, 0, None));
                }
                for w in 0..words {
                    let rem = (n - w * 64).min(64);
                    let base_m = mask.map_or(u64::MAX, |m| m[w]);
                    let mut m = base_m & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                    let base = w * 64;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        let r = base + b;
                        let v = first.wrapping_add((r as i64).wrapping_mul(step));
                        if cmp.matches(v) {
                            sum += v as i128;
                            cnt += 1;
                            if v < min_v {
                                min_v = v;
                            }
                            if v > max_v {
                                max_v = v;
                            }
                        }
                        m &= m - 1;
                    }
                }
            }
            Int64Model::BitPacked => {
                let min_hdr = hdr.min_i64;
                let max_u = (hdr.max_i64 as u64).wrapping_sub(min_hdr as u64);
                let mut u_buf = [0u64; PFOR_FRAME_ROWS];
                for w in 0..words {
                    let rem = (n - w * 64).min(64);
                    let base_m = mask.map_or(u64::MAX, |m| m[w]);
                    let mut m = base_m & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                    if m == 0 {
                        continue;
                    }
                    let base = w * 64;
                    if m.count_ones() <= 16 {
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            let off = read_bits_u64(body, base + b, hdr.bit_width)?;
                            let v = (min_hdr as u64).wrapping_add(off) as i64;
                            if cmp.matches(v) {
                                sum += v as i128;
                                cnt += 1;
                                if v < min_v {
                                    min_v = v;
                                }
                                if v > max_v {
                                    max_v = v;
                                }
                            }
                            m &= m - 1;
                        }
                    } else {
                        unpack_tile_u64(body, base, rem, hdr.bit_width, &mut u_buf)?;
                        match cmp {
                            Int64Cmp::Between(lo, hi) if lo <= hi => {
                                let u_lo = if lo <= min_hdr {
                                    0u64
                                } else {
                                    (lo as u64).wrapping_sub(min_hdr as u64)
                                };
                                let u_hi = if hi >= hdr.max_i64 {
                                    max_u
                                } else {
                                    (hi as u64).wrapping_sub(min_hdr as u64)
                                };
                                if u_lo <= u_hi {
                                    let span = u_hi - u_lo;
                                    if m == tail_valid_mask(rem) {
                                        for &u in &u_buf[..rem] {
                                            if u.wrapping_sub(u_lo) <= span {
                                                let v = (min_hdr as u64).wrapping_add(u) as i64;
                                                sum += v as i128;
                                                cnt += 1;
                                                if v < min_v {
                                                    min_v = v;
                                                }
                                                if v > max_v {
                                                    max_v = v;
                                                }
                                            }
                                        }
                                    } else {
                                        while m != 0 {
                                            let b = m.trailing_zeros() as usize;
                                            let u = u_buf[b];
                                            if u.wrapping_sub(u_lo) <= span {
                                                let v = (min_hdr as u64).wrapping_add(u) as i64;
                                                sum += v as i128;
                                                cnt += 1;
                                                if v < min_v {
                                                    min_v = v;
                                                }
                                                if v > max_v {
                                                    max_v = v;
                                                }
                                            }
                                            m &= m - 1;
                                        }
                                    }
                                }
                            }
                            _ => {
                                while m != 0 {
                                    let b = m.trailing_zeros() as usize;
                                    let v = (min_hdr as u64).wrapping_add(u_buf[b]) as i64;
                                    if cmp.matches(v) {
                                        sum += v as i128;
                                        cnt += 1;
                                        if v < min_v {
                                            min_v = v;
                                        }
                                        if v > max_v {
                                            max_v = v;
                                        }
                                    }
                                    m &= m - 1;
                                }
                            }
                        }
                    }
                }
            }
            Int64Model::PforDelta256 => {
                if body.len() < 4 {
                    return Err(Error::Truncated);
                }
                let num_frames = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                let mut frame_vals = [0i64; PFOR_FRAME_ROWS];
                for frame_idx in 0..num_frames {
                    let w0 = frame_idx * 4;
                    if w0 >= words {
                        break;
                    }
                    let w_end = (w0 + 4).min(words);
                    let mut mw = [0u64; 4];
                    let mut any = 0u64;
                    for k in 0..(w_end - w0) {
                        let w = w0 + k;
                        let rem = (n - w * 64).min(64);
                        let base_m = mask.map_or(u64::MAX, |m| m[w]);
                        let active = base_m & !null_word_64(null_bitmap, w) & tail_valid_mask(rem);
                        mw[k] = active;
                        any |= active;
                    }
                    if any == 0 {
                        continue;
                    }
                    let hdr_off = 4 + frame_idx * PFOR_FRAME_HDR_LEN;
                    let fhdr = body
                        .get(hdr_off..hdr_off + PFOR_FRAME_HDR_LEN)
                        .ok_or(Error::Truncated)?;
                    let fmin = i64::from_le_bytes(fhdr[8..16].try_into().unwrap());
                    let fmax = i64::from_le_bytes(fhdr[16..24].try_into().unwrap());
                    if !cmp.overlaps_range(fmin, fmax) {
                        continue;
                    }
                    let (frame_rows, _, _) =
                        Self::decode_pfor_frame(body, num_frames, frame_idx, n, &mut frame_vals)?;
                    if cmp.fully_covered_by(fmin, fmax) {
                        for k in 0..(w_end - w0) {
                            let mut m = mw[k];
                            let local_base = k * 64;
                            while m != 0 {
                                let b = m.trailing_zeros() as usize;
                                let v = frame_vals[local_base + b];
                                sum += v as i128;
                                cnt += 1;
                                if v < min_v {
                                    min_v = v;
                                }
                                if v > max_v {
                                    max_v = v;
                                }
                                m &= m - 1;
                            }
                        }
                        continue;
                    }
                    if mask.is_none() && null_bitmap.is_none() {
                        match cmp {
                            Int64Cmp::Between(lo, hi) if lo <= hi => {
                                let span = (hi as u64).wrapping_sub(lo as u64);
                                for &v in &frame_vals[..frame_rows] {
                                    if matches_between_fast(v, lo, span) {
                                        sum += v as i128;
                                        cnt += 1;
                                        if v < min_v {
                                            min_v = v;
                                        }
                                        if v > max_v {
                                            max_v = v;
                                        }
                                    }
                                }
                            }
                            _ => {
                                for &v in &frame_vals[..frame_rows] {
                                    if cmp.matches(v) {
                                        sum += v as i128;
                                        cnt += 1;
                                        if v < min_v {
                                            min_v = v;
                                        }
                                        if v > max_v {
                                            max_v = v;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        match cmp {
                            Int64Cmp::Between(lo, hi) if lo <= hi => {
                                let span = (hi as u64).wrapping_sub(lo as u64);
                                for k in 0..(w_end - w0) {
                                    let mut m = mw[k];
                                    let local_base = k * 64;
                                    while m != 0 {
                                        let b = m.trailing_zeros() as usize;
                                        let v = frame_vals[local_base + b];
                                        if matches_between_fast(v, lo, span) {
                                            sum += v as i128;
                                            cnt += 1;
                                            if v < min_v {
                                                min_v = v;
                                            }
                                            if v > max_v {
                                                max_v = v;
                                            }
                                        }
                                        m &= m - 1;
                                    }
                                }
                            }
                            _ => {
                                for k in 0..(w_end - w0) {
                                    let mut m = mw[k];
                                    let local_base = k * 64;
                                    while m != 0 {
                                        let b = m.trailing_zeros() as usize;
                                        let v = frame_vals[local_base + b];
                                        if cmp.matches(v) {
                                            sum += v as i128;
                                            cnt += 1;
                                            if v < min_v {
                                                min_v = v;
                                            }
                                            if v > max_v {
                                                max_v = v;
                                            }
                                        }
                                        m &= m - 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((sum, cnt, (cnt > 0).then_some((min_v, max_v))))
    }

    /// Materialize all `i64` values when a downstream caller explicitly requires `&[i64]`.
    pub fn decode_all(blob: &[u8]) -> Result<Vec<i64>> {
        let hdr = Self::header(blob)?;
        let mut out = Vec::with_capacity(hdr.row_count as usize);
        Self::scan_tiles_256(blob, |_, tile| {
            out.extend_from_slice(tile);
        })?;
        Ok(out)
    }
}
