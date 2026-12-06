use vxg::bincol::{
    is_null_bit, pack_bits_u64, read_bits_u64, unpack_tile_u64, DictBytesBlock, Int64Block,
    Int64Cmp, Int64Model, SortedLeafPage,
};
use vxg::Error;

#[test]
fn bit_packing_all_widths_roundtrip() {
    for width in 0u8..=64 {
        let mask = if width == 64 {
            u64::MAX
        } else if width == 0 {
            0
        } else {
            (1u64 << width) - 1
        };
        let vals: Vec<u64> = (0usize..300)
            .map(|i| {
                let raw = (i as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left((i % 64) as u32);
                raw & mask
            })
            .collect();
        let mut buf = Vec::new();
        pack_bits_u64(vals.iter().copied(), width, &mut buf);
        for (i, &expected) in vals.iter().enumerate() {
            assert_eq!(read_bits_u64(&buf, i, width).unwrap(), expected, "width={width} idx={i}");
        }
        let mut tile = [0u64; 256];
        unpack_tile_u64(&buf, 0, 256, width, &mut tile).unwrap();
        assert_eq!(&tile[..], &vals[..256], "tile 0 width={width}");
        unpack_tile_u64(&buf, 256, 44, width, &mut tile).unwrap();
        assert_eq!(&tile[..44], &vals[256..], "tile 1 width={width}");
    }
}

#[test]
fn int64_block_models_and_compressed_ops() {
    // 1. Constant
    let c_vals = vec![-42_i64; 5000];
    let c_blob = Int64Block::encode(&c_vals);
    assert_eq!(Int64Block::header(&c_blob).unwrap().model, Int64Model::Constant);
    assert_eq!(c_blob.len(), 32);
    assert_eq!(Int64Block::get(&c_blob, 4999).unwrap(), -42);
    assert_eq!(Int64Block::sum_i128(&c_blob, None).unwrap(), (-42 * 5000, 5000));
    assert_eq!(Int64Block::min_max(&c_blob, None).unwrap(), Some((-42, -42, 5000)));
    assert_eq!(Int64Block::decode_all(&c_blob).unwrap(), c_vals);

    // 2. Affine (1..=65536 and negative descending)
    let a_vals: Vec<i64> = (1..=65_536).collect();
    let a_blob = Int64Block::encode(&a_vals);
    assert_eq!(Int64Block::header(&a_blob).unwrap().model, Int64Model::Affine);
    assert_eq!(a_blob.len(), 48);
    assert_eq!(Int64Block::get(&a_blob, 0).unwrap(), 1);
    assert_eq!(Int64Block::get(&a_blob, 65_535).unwrap(), 65_536);
    let expected_sum: i128 = (65_536_i128 * 65_537_i128) / 2;
    assert_eq!(Int64Block::sum_i128(&a_blob, None).unwrap(), (expected_sum, 65_536));
    let mut hits = Vec::new();
    Int64Block::filter_indices(&a_blob, Int64Cmp::Eq(12345), None, &mut hits).unwrap();
    assert_eq!(hits, vec![12344]);

    let neg_aff: Vec<i64> = (0..1000).map(|i| 500 - i * 3).collect();
    let na_blob = Int64Block::encode(&neg_aff);
    assert_eq!(Int64Block::header(&na_blob).unwrap().model, Int64Model::Affine);
    assert_eq!(Int64Block::decode_all(&na_blob).unwrap(), neg_aff);
    hits.clear();
    Int64Block::filter_indices(&na_blob, Int64Cmp::Between(-10, 20), None, &mut hits).unwrap();
    let ref_hits: Vec<u32> = neg_aff
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v >= -10 && v <= 20)
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(hits, ref_hits);

    // 3. BitPacked with pseudo-random signed scatter & 64-bit full span
    let bp_vals: Vec<i64> = (0..1200u64)
        .map(|i| {
            let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i << 7);
            -500 + ((h % 1000) as i64)
        })
        .collect();
    let bp_blob = Int64Block::encode(&bp_vals);
    assert_eq!(Int64Block::header(&bp_blob).unwrap().model, Int64Model::BitPacked);
    assert_eq!(Int64Block::decode_all(&bp_blob).unwrap(), bp_vals);
    let bp_sum: i128 = bp_vals.iter().map(|&v| v as i128).sum();
    assert_eq!(Int64Block::sum_i128(&bp_blob, None).unwrap(), (bp_sum, 1200));

    let extreme = vec![i64::MIN, -1, 0, 1, i64::MAX, i64::MIN + 7];
    let ex_blob = Int64Block::encode(&extreme);
    assert_eq!(Int64Block::header(&ex_blob).unwrap().model, Int64Model::BitPacked);
    assert_eq!(Int64Block::header(&ex_blob).unwrap().bit_width, 64);
    assert_eq!(Int64Block::decode_all(&ex_blob).unwrap(), extreme);
    for (i, &v) in extreme.iter().enumerate() {
        assert_eq!(Int64Block::get(&ex_blob, i).unwrap(), v);
    }
    let ex_sum: i128 = extreme.iter().map(|&v| v as i128).sum();
    assert_eq!(Int64Block::sum_i128(&ex_blob, None).unwrap(), (ex_sum, 6));

    // 4. PforDelta256 (cumulative counter with periodic huge resets)
    let mut pfor_vals = Vec::with_capacity(4096);
    let mut cur = 10_000_000i64;
    for i in 0..4096 {
        if i % 300 == 0 {
            cur = 10_000_000 + (i as i64) * 1000;
        } else {
            cur += (i % 7) as i64;
        }
        pfor_vals.push(cur);
    }
    let pf_blob = Int64Block::encode(&pfor_vals);
    assert_eq!(Int64Block::header(&pf_blob).unwrap().model, Int64Model::PforDelta256);
    assert_eq!(Int64Block::decode_all(&pf_blob).unwrap(), pfor_vals);
    Int64Block::verify_crc(&pf_blob).unwrap();
    for idx in [0usize, 1, 255, 256, 300, 1200, 4095] {
        assert_eq!(Int64Block::get(&pf_blob, idx).unwrap(), pfor_vals[idx]);
    }
    let pf_sum: i128 = pfor_vals.iter().map(|&v| v as i128).sum();
    assert_eq!(Int64Block::sum_i128(&pf_blob, None).unwrap(), (pf_sum, 4096));

    // Null-masked sum & filter parity
    let mut null_bytes = vec![0u8; 4096 / 8];
    for i in (0..4096).step_by(5) {
        null_bytes[i >> 3] |= 1u8 << (i & 7);
    }
    let masked_sum: i128 = pfor_vals
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 5 != 0)
        .map(|(_, &v)| v as i128)
        .sum();
    let masked_cnt = (0..4096).filter(|i| i % 5 != 0).count() as u64;
    assert_eq!(
        Int64Block::sum_i128(&pf_blob, Some(&null_bytes)).unwrap(),
        (masked_sum, masked_cnt)
    );
    hits.clear();
    Int64Block::filter_indices(
        &pf_blob,
        Int64Cmp::Gt(12_000_000),
        Some(&null_bytes),
        &mut hits,
    )
    .unwrap();
    let ref_pf_hits: Vec<u32> = pfor_vals
        .iter()
        .enumerate()
        .filter(|(i, &v)| i % 5 != 0 && v > 12_000_000)
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(hits, ref_pf_hits);

    // CRC corruption detection
    let mut corrupt = pf_blob.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xFF;
    assert!(matches!(
        Int64Block::verify_crc(&corrupt),
        Err(Error::Checksum { .. })
    ));
}

#[test]
fn dict_bytes_block_sorted_front_coded_ops() {
    let raw_dict: Vec<Vec<u8>> = (0..250)
        .map(|i| format!("tenant-prod-us-east-{:04}-service", (i * 37) % 250).into_bytes())
        .collect();
    let dict_refs: Vec<&[u8]> = raw_dict.iter().map(Vec::as_slice).collect();
    let codes: Vec<u16> = (0..4000).map(|i| ((i * 13) % 250) as u16).collect();
    let blob = DictBytesBlock::encode(&dict_refs, &codes).unwrap();
    DictBytesBlock::verify_crc(&blob).unwrap();

    let hdr = DictBytesBlock::header(&blob).unwrap();
    assert_eq!(hdr.dict_len, 250);
    assert_eq!(hdr.code_width, 8);
    assert_eq!(hdr.row_count, 4000);

    let mut cell = Vec::new();
    for (r, &orig_c) in codes.iter().enumerate() {
        DictBytesBlock::get_into(&blob, r, &mut cell).unwrap();
        assert_eq!(cell.as_slice(), dict_refs[orig_c as usize]);
    }

    let target = b"tenant-prod-us-east-0123-service";
    let mut hits = Vec::new();
    DictBytesBlock::filter_eq(&blob, target, None, &mut hits).unwrap();
    let expected: Vec<u32> = codes
        .iter()
        .enumerate()
        .filter(|&(_, &c)| dict_refs[c as usize] == target)
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(hits, expected);

    // Absent key
    assert_eq!(
        DictBytesBlock::find_code_eq(&blob, b"does-not-exist").unwrap(),
        None
    );

    // Dictionary predicate pushdown
    hits.clear();
    DictBytesBlock::filter_pred_dict(
        &blob,
        |s| s.starts_with(b"tenant-prod-us-east-00"),
        None,
        &mut hits,
    )
    .unwrap();
    let pred_expected: Vec<u32> = codes
        .iter()
        .enumerate()
        .filter(|&(_, &c)| dict_refs[c as usize].starts_with(b"tenant-prod-us-east-00"))
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(hits, pred_expected);
}

#[test]
fn sorted_leaf_page_int64_and_front_coded() {
    // Subtype 0: Int64Unique
    let entries: Vec<(i64, u64)> = (0..1000)
        .map(|i| (-5000 + i * 7, 1_000_000 + (i as u64) * 3))
        .collect();
    let blob = SortedLeafPage::encode_int64_unique(&entries, true).unwrap();
    assert_eq!(SortedLeafPage::count(&blob).unwrap(), 1000);
    for &(k, c) in &entries {
        assert_eq!(SortedLeafPage::lookup_i64(&blob, k).unwrap(), Some(c));
        assert_eq!(SortedLeafPage::lookup_i64(&blob, k + 1).unwrap(), None);
    }
    assert_eq!(SortedLeafPage::lookup_i64(&blob, -99999).unwrap(), None);
    assert_eq!(SortedLeafPage::lookup_i64(&blob, 99999).unwrap(), None);

    let mut ranged = Vec::new();
    SortedLeafPage::range_i64(&blob, Some((-4950, true)), Some((-4800, false)), |k, c| {
        ranged.push((k, c));
        true
    })
    .unwrap();
    let exp_range: Vec<(i64, u64)> = entries
        .iter()
        .copied()
        .filter(|&(k, _)| k >= -4950 && k < -4800)
        .collect();
    assert_eq!(ranged, exp_range);
    assert_eq!(SortedLeafPage::decode_all_i64(&blob).unwrap(), entries);

    // Subtype 1: FrontCodedGeneric with multi-CTID posting lists
    let generic: Vec<(Vec<u8>, Vec<u64>)> = (0..300)
        .map(|i| {
            let k = format!("org_acme/project_{:04}/item", i).into_bytes();
            let ctids = vec![10 + (i as u64) * 5, 12 + (i as u64) * 5, 100 + (i as u64) * 5];
            (k, ctids)
        })
        .collect();
    let g_blob = SortedLeafPage::encode_front_coded(&generic, true).unwrap();
    let mut got_ctids = Vec::new();
    for (k, ctids) in &generic {
        got_ctids.clear();
        assert!(SortedLeafPage::lookup_key(&g_blob, k, &mut got_ctids).unwrap());
        assert_eq!(&got_ctids, ctids);
        assert_eq!(SortedLeafPage::count_key(&g_blob, k).unwrap(), ctids.len() as u64);
    }
    assert!(!SortedLeafPage::lookup_key(&g_blob, b"org_acme/missing", &mut got_ctids).unwrap());
    assert_eq!(SortedLeafPage::count_key(&g_blob, b"org_acme/missing").unwrap(), 0);
    assert_eq!(SortedLeafPage::decode_all_generic(&g_blob).unwrap(), generic);
}

fn mask_to_indices(mask: &[u64], n: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for r in 0..n {
        if ((mask[r >> 6] >> (r & 63)) & 1) != 0 {
            out.push(r as u32);
        }
    }
    out
}

fn ref_agg(
    vals: &[i64],
    nb: Option<&[u8]>,
    pre_mask: Option<&[u64]>,
    cmp: Int64Cmp,
) -> (i128, u64, Option<(i64, i64)>) {
    let mut sum = 0i128;
    let mut cnt = 0u64;
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    for (r, &v) in vals.iter().enumerate() {
        if is_null_bit(nb, r) {
            continue;
        }
        if let Some(m) = pre_mask {
            if ((m[r >> 6] >> (r & 63)) & 1) == 0 {
                continue;
            }
        }
        if !cmp.matches(v) {
            continue;
        }
        sum += v as i128;
        cnt += 1;
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (sum, cnt, (cnt > 0).then_some((lo, hi)))
}

#[test]
fn bincol_mask_filter_and_fused_agg_all_models_and_sizes() {
    let cases_cmps = [
        Int64Cmp::Eq(2000),
        Int64Cmp::Ne(2000),
        Int64Cmp::Lt(0),
        Int64Cmp::Le(i64::MIN + 10),
        Int64Cmp::Gt(i64::MAX - 10),
        Int64Cmp::Ge(5000),
        Int64Cmp::Between(2000, 7000),
        Int64Cmp::Between(500, 100), // inverted empty range
        Int64Cmp::Between(i64::MIN, i64::MAX),
    ];

    for n in [0usize, 1, 63, 64, 65, 255, 256, 257, 1000] {
        let mut null_bytes = vec![0u8; n.div_ceil(8)];
        for r in (0..n).step_by(7) {
            null_bytes[r >> 3] |= 1u8 << (r & 7);
        }
        let mut pre_mask = vec![0u64; n.div_ceil(64).max(1)];
        for r in 0..n {
            if r % 3 != 1 {
                pre_mask[r >> 6] |= 1u64 << (r & 63);
            }
        }

        // Test all 4 models including `(g * 37) % 10000` (PforDelta256 when >= 256 rows)
        let const_vals = vec![2500i64; n];
        let affine_vals: Vec<i64> = (0..n).map(|g| 1000 + (g as i64) * 5).collect();
        let bitpacked_vals: Vec<i64> = (0..n)
            .map(|g| {
                let h = (g as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13);
                (h % 9500) as i64
            })
            .collect();
        let pfor_pattern: Vec<i64> = (0..n).map(|g| (((g + 1) * 37) % 10000) as i64).collect();
        let extreme_vals: Vec<i64> = (0..n)
            .map(|g| match g % 4 {
                0 => i64::MIN,
                1 => i64::MAX,
                2 => 4200,
                _ => -17,
            })
            .collect();

        for vals in [
            const_vals,
            affine_vals,
            bitpacked_vals,
            pfor_pattern,
            extreme_vals,
        ] {
            let blob = Int64Block::encode(&vals);
            let words = n.div_ceil(64);
            for nb_opt in [None, Some(null_bytes.as_slice())] {
                // Unfiltered agg_masked with pre_mask
                if words > 0 {
                    let got_agg = Int64Block::agg_masked(&blob, nb_opt, &pre_mask).unwrap();
                    let exp_agg =
                        ref_agg(&vals, nb_opt, Some(&pre_mask), Int64Cmp::Between(i64::MIN, i64::MAX));
                    assert_eq!(got_agg, exp_agg, "agg_masked n={n}");

                    let mut visited = Vec::new();
                    Int64Block::for_each_masked(&blob, nb_opt, &pre_mask, |r, v| {
                        visited.push((r, v));
                    })
                    .unwrap();
                    let exp_vis: Vec<(usize, i64)> = vals
                        .iter()
                        .enumerate()
                        .filter(|&(r, _)| !is_null_bit(nb_opt, r) && r % 3 != 1)
                        .map(|(r, &v)| (r, v))
                        .collect();
                    assert_eq!(visited, exp_vis, "for_each_masked n={n}");
                }

                for &cmp in &cases_cmps {
                    let mut mask = vec![u64::MAX; words.max(1)];
                    let any = Int64Block::filter_mask(&blob, cmp, nb_opt, &mut mask, false).unwrap();
                    let exp_idx: Vec<u32> = vals
                        .iter()
                        .enumerate()
                        .filter(|&(r, &v)| !is_null_bit(nb_opt, r) && cmp.matches(v))
                        .map(|(r, _)| r as u32)
                        .collect();
                    assert_eq!(any, !exp_idx.is_empty());
                    assert_eq!(mask_to_indices(&mask, n), exp_idx, "filter_mask n={n} cmp={cmp:?}");

                    let mut mask_inter = pre_mask.clone();
                    let any_i =
                        Int64Block::filter_mask(&blob, cmp, nb_opt, &mut mask_inter, true).unwrap();
                    let exp_inter: Vec<u32> = vals
                        .iter()
                        .enumerate()
                        .filter(|&(r, &v)| {
                            !is_null_bit(nb_opt, r) && (r % 3 != 1) && cmp.matches(v)
                        })
                        .map(|(r, _)| r as u32)
                        .collect();
                    assert_eq!(any_i, !exp_inter.is_empty());
                    assert_eq!(mask_to_indices(&mask_inter, n), exp_inter);

                    assert_eq!(
                        Int64Block::filter_and_agg_masked(&blob, cmp, nb_opt, None).unwrap(),
                        ref_agg(&vals, nb_opt, None, cmp),
                        "fused unfiltered n={n} cmp={cmp:?}"
                    );
                    if words > 0 {
                        assert_eq!(
                            Int64Block::filter_and_agg_masked(&blob, cmp, nb_opt, Some(&pre_mask))
                                .unwrap(),
                            ref_agg(&vals, nb_opt, Some(&pre_mask), cmp),
                            "fused masked n={n} cmp={cmp:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dict_bytes_block_mask_filters_and_tile_unpack_all_widths() {
    for dict_len in [1usize, 5, 300] {
        let dict_strs: Vec<Vec<u8>> = (0..dict_len)
            .map(|i| format!("region-{:04}", i).into_bytes())
            .collect();
        let dict_refs: Vec<&[u8]> = dict_strs.iter().map(Vec::as_slice).collect();
        for n in [0usize, 1, 63, 64, 65, 256, 700] {
            let codes: Vec<u16> = (0..n).map(|i| (i % dict_len) as u16).collect();
            let blob = DictBytesBlock::encode(&dict_refs, &codes).unwrap();
            let words = n.div_ceil(64);

            // Tile unpack + read_code parity
            let mut tile = [0u16; 256];
            let mut pos = 0usize;
            while pos < n {
                let got = DictBytesBlock::unpack_codes_tile_256(&blob, pos, &mut tile).unwrap();
                assert_eq!(got, (n - pos).min(256));
                for j in 0..got {
                    let single = DictBytesBlock::read_code(&blob, pos + j).unwrap();
                    assert_eq!(tile[j], single);
                }
                pos += got;
            }
            assert_eq!(
                DictBytesBlock::unpack_codes_tile_256(&blob, n, &mut tile).unwrap(),
                0
            );

            let mut null_bytes = vec![0u8; n.div_ceil(8)];
            for r in (0..n).step_by(6) {
                null_bytes[r >> 3] |= 1u8 << (r & 7);
            }
            let mut pre = vec![0u64; words.max(1)];
            for r in 0..n {
                if r % 2 == 0 {
                    pre[r >> 6] |= 1u64 << (r & 63);
                }
            }

            let target = b"region-0000";
            for nb_opt in [None, Some(null_bytes.as_slice())] {
                let mut m1 = vec![u64::MAX; words.max(1)];
                let any1 = DictBytesBlock::filter_eq_mask(&blob, target, nb_opt, &mut m1, false)
                    .unwrap();
                let exp1: Vec<u32> = (0..n)
                    .filter(|&r| !is_null_bit(nb_opt, r) && dict_refs[codes[r] as usize] == target)
                    .map(|r| r as u32)
                    .collect();
                assert_eq!(any1, !exp1.is_empty());
                assert_eq!(mask_to_indices(&m1, n), exp1);

                let mut m2 = pre.clone();
                let any2 = DictBytesBlock::filter_pred_dict_mask(
                    &blob,
                    |s| s.ends_with(b"0000") || s.ends_with(b"0002"),
                    nb_opt,
                    &mut m2,
                    true,
                )
                .unwrap();
                let exp2: Vec<u32> = (0..n)
                    .filter(|&r| {
                        !is_null_bit(nb_opt, r)
                            && (r % 2 == 0)
                            && (dict_refs[codes[r] as usize].ends_with(b"0000")
                                || dict_refs[codes[r] as usize].ends_with(b"0002"))
                    })
                    .map(|r| r as u32)
                    .collect();
                assert_eq!(any2, !exp2.is_empty());
                assert_eq!(mask_to_indices(&m2, n), exp2);

                let mut m3 = vec![u64::MAX; words.max(1)];
                assert!(
                    !DictBytesBlock::filter_eq_mask(&blob, b"absent-key", nb_opt, &mut m3, false)
                        .unwrap()
                );
                assert!(m3[..words].iter().all(|&w| w == 0));
            }
        }
    }
}
