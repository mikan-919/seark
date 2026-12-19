use seark_core::checked_slice::CheckedSlice;
use seark_core::srk_format::{DenseQuant, SectionKind, SrkFlags, SrkView};
use seark_core::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};
use seark_core::tombstone::{
    DocRef, LiveDocRef, OverlayTombstones, PackGenLayer, TombstoneError, TombstoneFileBuilder,
    TombstoneFileView,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn make_pack(pack_id_hash: u64, gen_id: u16, num_docs: u32, pack_deleted: &[u32]) -> Vec<u8> {
    let flags_raw = if gen_id == 0 { 0 } else { SrkFlags::IS_DELTA };
    let meta = SrkPackMeta {
        flags: SrkFlags::from_bits(flags_raw).unwrap(),
        num_docs,
        dense_dim: 64,
        dense_quant: DenseQuant::Binary1b,
        model_id_hash: 0xDEAD_BEEF_0000_0001,
        generation_id: gen_id,
        pack_id_hash,
    };
    let tombs = encode_tombstone_bitset(num_docs, pack_deleted).unwrap();
    let mut builder = SrkBuilder::new();
    builder.add_section(SrkSectionInput {
        kind: SectionKind::TombstoneBitset,
        flags: 0,
        elem_count: u64::from(num_docs),
        payload: tombs,
    });
    builder.build(&meta).unwrap()
}

#[test]
fn multi_gen_overlay_union_and_order_invariance() {
    let pack_id = 0xCAFE_BABE_1234_5678u64;

    let base_bytes = make_pack(pack_id, 0, 100, &[0, 5, 10]);
    let d1_bytes = make_pack(pack_id, 1, 20, &[1, 19]);
    let d2_bytes = make_pack(pack_id, 2, 15, &[0]);
    let d5_bytes = make_pack(pack_id, 5, 10, &[3, 7]);

    let base_view = SrkView::parse(&base_bytes).unwrap();
    let d1_view = SrkView::parse(&d1_bytes).unwrap();
    let d2_view = SrkView::parse(&d2_bytes).unwrap();
    let d5_view = SrkView::parse(&d5_bytes).unwrap();

    let mut tomb_builder = TombstoneFileBuilder::new(pack_id, 42);
    tomb_builder.add_generation(0, 100, &[5, 20, 99]).unwrap();
    tomb_builder.add_generation(2, 15, &[14]).unwrap();
    tomb_builder.add_generation(5, 10, &[8]).unwrap();
    let tomb_bytes = tomb_builder.build().unwrap();
    let tomb_view = TombstoneFileView::parse(&tomb_bytes).unwrap();
    assert_eq!(tomb_view.tombstone_seq(), 42);

    let layers = vec![
        PackGenLayer {
            gen_id: 0,
            num_docs: base_view.header().num_docs,
            pack_tombstones: base_view
                .section_slice(SectionKind::TombstoneBitset)
                .unwrap(),
        },
        PackGenLayer {
            gen_id: 1,
            num_docs: d1_view.header().num_docs,
            pack_tombstones: d1_view.section_slice(SectionKind::TombstoneBitset).unwrap(),
        },
        PackGenLayer {
            gen_id: 2,
            num_docs: d2_view.header().num_docs,
            pack_tombstones: d2_view.section_slice(SectionKind::TombstoneBitset).unwrap(),
        },
        PackGenLayer {
            gen_id: 5,
            num_docs: d5_view.header().num_docs,
            pack_tombstones: d5_view.section_slice(SectionKind::TombstoneBitset).unwrap(),
        },
    ];
    let overlay = OverlayTombstones::new(pack_id, layers, Some(tomb_view)).unwrap();

    assert!(overlay.is_deleted(DocRef {
        gen_id: 3,
        local_doc_id: 0
    }));
    assert!(
        overlay
            .admit(DocRef {
                gen_id: 3,
                local_doc_id: 0
            })
            .is_none()
    );
    assert!(overlay.is_deleted(DocRef {
        gen_id: 0,
        local_doc_id: 100
    }));
    assert!(
        overlay
            .admit(DocRef {
                gen_id: 0,
                local_doc_id: 100
            })
            .is_none()
    );

    let mut all_candidates = Vec::new();
    for (g, n) in [(0u16, 100u32), (1, 20), (2, 15), (5, 10)] {
        for id in 0..n {
            all_candidates.push(DocRef {
                gen_id: g,
                local_doc_id: id,
            });
        }
    }

    let expected_deleted: &[(u16, u32)] = &[
        (0, 0),
        (0, 5),
        (0, 10),
        (0, 20),
        (0, 99),
        (1, 1),
        (1, 19),
        (2, 0),
        (2, 14),
        (5, 3),
        (5, 7),
        (5, 8),
    ];

    let mut baseline_live: Vec<LiveDocRef> = all_candidates
        .iter()
        .filter_map(|&d| overlay.admit(d))
        .collect();
    baseline_live.sort();

    assert_eq!(
        baseline_live.len(),
        all_candidates.len() - expected_deleted.len()
    );
    for &(g, id) in expected_deleted {
        let doc = DocRef {
            gen_id: g,
            local_doc_id: id,
        };
        assert!(overlay.is_deleted(doc));
        assert!(overlay.admit(doc).is_none());
    }

    let mut rng = SplitMix64::new(0x0123_4567_89AB_CDEF);
    let mut permuted = all_candidates.clone();
    for _ in 0..100 {
        rng.shuffle(&mut permuted);
        let mut live: Vec<LiveDocRef> = permuted.iter().filter_map(|&d| overlay.admit(d)).collect();
        live.sort();
        assert_eq!(live, baseline_live);
    }
}

#[test]
fn pack_id_hash_mismatch_rejected() {
    let pack_a = 1u64;
    let pack_b = 2u64;
    let bs = [0u8; 16];
    let mut tb = TombstoneFileBuilder::new(pack_b, 1);
    tb.add_generation(0, 100, &[1]).unwrap();
    let tomb_bytes = tb.build().unwrap();
    let tomb_view = TombstoneFileView::parse(&tomb_bytes).unwrap();

    let err = OverlayTombstones::new(
        pack_a,
        vec![PackGenLayer {
            gen_id: 0,
            num_docs: 100,
            pack_tombstones: Some(CheckedSlice::new(&bs)),
        }],
        Some(tomb_view),
    )
    .unwrap_err();
    assert_eq!(
        err,
        TombstoneError::PackIdMismatch {
            expected: pack_a,
            actual: pack_b
        }
    );
}

#[test]
fn compaction_threshold_exact_15_percent_boundary() {
    let pack_id = 0x5555u64;

    let bs_15 = encode_tombstone_bitset(100, &(0..15).collect::<Vec<_>>()).unwrap();
    let ov_15 = OverlayTombstones::new(
        pack_id,
        vec![PackGenLayer {
            gen_id: 0,
            num_docs: 100,
            pack_tombstones: Some(CheckedSlice::new(&bs_15)),
        }],
        None,
    )
    .unwrap();
    assert!(!ov_15.compaction_needed());

    let bs_16 = encode_tombstone_bitset(100, &(0..16).collect::<Vec<_>>()).unwrap();
    let ov_16 = OverlayTombstones::new(
        pack_id,
        vec![PackGenLayer {
            gen_id: 0,
            num_docs: 100,
            pack_tombstones: Some(CheckedSlice::new(&bs_16)),
        }],
        None,
    )
    .unwrap();
    assert!(ov_16.compaction_needed());

    let ov_delta_15 = OverlayTombstones::new(
        pack_id,
        vec![
            PackGenLayer {
                gen_id: 0,
                num_docs: 100,
                pack_tombstones: None,
            },
            PackGenLayer {
                gen_id: 1,
                num_docs: 15,
                pack_tombstones: None,
            },
        ],
        None,
    )
    .unwrap();
    assert!(!ov_delta_15.compaction_needed());

    let ov_delta_16 = OverlayTombstones::new(
        pack_id,
        vec![
            PackGenLayer {
                gen_id: 0,
                num_docs: 100,
                pack_tombstones: None,
            },
            PackGenLayer {
                gen_id: 1,
                num_docs: 16,
                pack_tombstones: None,
            },
        ],
        None,
    )
    .unwrap();
    assert!(ov_delta_16.compaction_needed());
}

#[test]
fn tombstones_bin_tamper_rejected() {
    let mut tb = TombstoneFileBuilder::new(999, 7);
    tb.add_generation(0, 64, &[2, 63]).unwrap();
    tb.add_generation(1, 32, &[0, 31]).unwrap();
    let mut bytes = tb.build().unwrap();
    assert!(TombstoneFileView::parse(&bytes).is_ok());

    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    assert!(matches!(
        TombstoneFileView::parse(&bytes),
        Err(TombstoneError::FooterBlake3Mismatch { .. })
    ));
}
