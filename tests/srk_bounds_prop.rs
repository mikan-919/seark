use seark_core::srk_format::{
    DenseQuant, SRK_ALIGN, SRK_FOOTER_LEN, SRK_HEADER_LEN, SectionKind, SrkFlags, SrkVerifyError,
    SrkView,
};
use seark_core::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};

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

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn build_valid_pack() -> Vec<u8> {
    let flags = SrkFlags::from_bits(SrkFlags::HAS_BODY_CHUNKS | SrkFlags::UNIT_NORM_DENSE).unwrap();
    let meta = SrkPackMeta {
        flags,
        num_docs: 130,
        dense_dim: 256,
        dense_quant: DenseQuant::RaBitQ,
        model_id_hash: 0x1122_3344_5566_7788,
        generation_id: 0,
        pack_id_hash: 0xAABB_CCDD_EEFF_0011,
    };

    let tombs = encode_tombstone_bitset(130, &[3, 64, 129]).unwrap();
    let mut builder = SrkBuilder::new();
    builder
        .add_section(SrkSectionInput {
            kind: SectionKind::TombstoneBitset,
            flags: 0,
            elem_count: 130,
            payload: tombs,
        })
        .add_section(SrkSectionInput {
            kind: SectionKind::BodyChunks,
            flags: 0,
            elem_count: 2,
            payload: b"hello world body chunk data".to_vec(),
        })
        .add_section(SrkSectionInput {
            kind: SectionKind::DenseCoarse,
            flags: 0,
            elem_count: 130,
            payload: vec![0x42u8; 96],
        });
    builder.build(&meta).unwrap()
}

#[test]
fn valid_srk_roundtrip_and_accessors() {
    let bytes = build_valid_pack();
    let view = SrkView::parse(&bytes).expect("valid pack must parse");
    assert_eq!(view.header().num_docs, 130);
    assert_eq!(view.header().dense_dim, 256);
    assert_eq!(view.header().dense_quant, DenseQuant::RaBitQ);
    assert_eq!(view.header().generation_id, 0);
    assert_eq!(view.sections().len(), 3);
    assert_eq!(view.sections()[0].kind, SectionKind::TombstoneBitset);
    assert_eq!(view.sections()[1].kind, SectionKind::DenseCoarse);
    assert_eq!(view.sections()[2].kind, SectionKind::BodyChunks);

    for entry in view.sections() {
        assert!(entry.offset >= SRK_HEADER_LEN);
        assert!(entry.offset.is_multiple_of(SRK_ALIGN));
        assert!(entry.offset + entry.byte_len <= view.header().file_byte_len - SRK_FOOTER_LEN);
    }

    assert_eq!(view.initial_tombstone_is_deleted(0), Ok(false));
    assert_eq!(view.initial_tombstone_is_deleted(3), Ok(true));
    assert_eq!(view.initial_tombstone_is_deleted(64), Ok(true));
    assert_eq!(view.initial_tombstone_is_deleted(129), Ok(true));
    assert!(matches!(
        view.initial_tombstone_is_deleted(130),
        Err(SrkVerifyError::DocIdOutOfRange { .. })
    ));
}

#[test]
fn explicit_adversarial_mutations_rejected() {
    let base = build_valid_pack();

    let mut b = base.clone();
    let off = 64 + 0x08;
    let orig = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
    b[off..off + 8].copy_from_slice(&(orig + 8).to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::UnalignedSectionOffset { .. })
    ));

    let mut b = base.clone();
    b[off..off + 8].copy_from_slice(&(u64::MAX - 16).to_le_bytes());
    assert!(SrkView::parse_structural(&b).is_err());

    let mut b = base.clone();
    let len_off = 64 + 0x10;
    b[len_off..len_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::SectionOutOfBounds { .. })
    ));

    let mut b = base.clone();
    b[64 + 32..64 + 34].copy_from_slice(&SectionKind::TombstoneBitset.as_u16().to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::UnsortedOrDuplicateSection { .. })
    ));

    let mut b = base.clone();
    let e0 = b[64..96].to_vec();
    let e1 = b[96..128].to_vec();
    b[64..96].copy_from_slice(&e1);
    b[96..128].copy_from_slice(&e0);
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::UnsortedOrDuplicateSection { .. })
    ));

    let mut b = base.clone();
    b[64 + 0x08..64 + 0x10].copy_from_slice(&64u64.to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::OverlappingRegions { .. })
    ));

    let mut b = base.clone();
    let body_end = (b.len() as u64) - SRK_FOOTER_LEN;
    let last_entry_off = 64 + 2 * 32;
    let s_off = u64::from_le_bytes(
        b[last_entry_off + 0x08..last_entry_off + 0x10]
            .try_into()
            .unwrap(),
    );
    let new_len = (body_end - s_off) + 1;
    b[last_entry_off + 0x10..last_entry_off + 0x18].copy_from_slice(&new_len.to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::SectionOutOfBounds { .. })
    ));

    let mut b = base.clone();
    b[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::InvalidGenerationId {
            is_delta: false,
            generation_id: 1
        })
    ));

    let mut b = base.clone();
    let new_flags = SrkFlags::HAS_BODY_CHUNKS | SrkFlags::IS_DELTA;
    b[0x0A..0x0C].copy_from_slice(&new_flags.to_le_bytes());
    b[0x1E..0x20].copy_from_slice(&0u16.to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::InvalidGenerationId {
            is_delta: true,
            generation_id: 0
        })
    ));

    let mut b = base.clone();
    b[0x10..0x12].copy_from_slice(&100u16.to_le_bytes());
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::InvalidDenseDim(100))
    ));

    let mut b = base.clone();
    b[0x13] = 1;
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::NonZeroReserved0(1))
    ));

    let mut b = base.clone();
    b[0x3F] = 0x80;
    assert!(matches!(
        SrkView::parse_structural(&b),
        Err(SrkVerifyError::NonZeroReservedExt(_))
    ));
}

#[test]
fn property_12000_random_mutations_always_rejected_without_panic() {
    let base = build_valid_pack();
    let mut rng = SplitMix64::new(0x5E4A_2024_CAFE_BABE);

    for iter in 0..10_000 {
        let mut mutated = base.clone();
        let idx = rng.next_usize(mutated.len());
        let flips = 1 + rng.next_usize(3);
        for f in 0..flips {
            let pos = (idx + f) % mutated.len();
            let bit = 1u8 << (rng.next_usize(8) as u8);
            mutated[pos] ^= bit;
        }
        let res = SrkView::parse(&mutated);
        assert!(
            res.is_err(),
            "mutation at iter={iter} (idx={idx}) unexpectedly passed SrkView::parse"
        );
    }

    for _ in 0..2_000 {
        let len = rng.next_usize(320);
        let mut buf = vec![0u8; len];
        for chunk in buf.chunks_mut(8) {
            let val = rng.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&val[..n]);
        }
        let _ = SrkView::parse_structural(&buf);
        let _ = SrkView::parse(&buf);
    }
}
