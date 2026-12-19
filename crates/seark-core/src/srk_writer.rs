use crate::hash::{blake3_hash, crc32c};
use crate::srk_format::{
    DenseQuant, SRK_ALIGN, SRK_HEADER_LEN, SRK_MAGIC, SRK_MAX_DOCS, SRK_MAX_SECTIONS,
    SRK_SECTION_ENTRY_LEN, SRK_VERSION, SectionKind, SrkFlags, SrkVerifyError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrkPackMeta {
    pub flags: SrkFlags,
    pub num_docs: u32,
    pub dense_dim: u16,
    pub dense_quant: DenseQuant,
    pub model_id_hash: u64,
    pub generation_id: u16,
    pub pack_id_hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SrkSectionInput {
    pub kind: SectionKind,
    pub flags: u16,
    pub elem_count: u64,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct SrkBuilder {
    sections: Vec<SrkSectionInput>,
}

impl SrkBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sections: Vec::new(),
        }
    }

    pub fn add_section(&mut self, section: SrkSectionInput) -> &mut Self {
        self.sections.push(section);
        self
    }

    pub fn build_pack(
        meta: &SrkPackMeta,
        sections: Vec<SrkSectionInput>,
    ) -> Result<Vec<u8>, SrkVerifyError> {
        let builder = Self { sections };
        builder.build(meta)
    }

    pub fn build(&self, meta: &SrkPackMeta) -> Result<Vec<u8>, SrkVerifyError> {
        if meta.num_docs == 0 || meta.num_docs > SRK_MAX_DOCS {
            return Err(SrkVerifyError::InvalidNumDocs(meta.num_docs));
        }
        if !(64..=4096).contains(&meta.dense_dim) || !meta.dense_dim.is_multiple_of(64) {
            return Err(SrkVerifyError::InvalidDenseDim(meta.dense_dim));
        }
        if (!meta.flags.is_delta() && meta.generation_id != 0)
            || (meta.flags.is_delta() && meta.generation_id == 0)
        {
            return Err(SrkVerifyError::InvalidGenerationId {
                is_delta: meta.flags.is_delta(),
                generation_id: meta.generation_id,
            });
        }
        if self.sections.is_empty() || self.sections.len() > SRK_MAX_SECTIONS {
            return Err(SrkVerifyError::InvalidSectionCount(
                u16::try_from(self.sections.len()).unwrap_or(u16::MAX),
            ));
        }

        let mut sorted: Vec<&SrkSectionInput> = self.sections.iter().collect();
        sorted.sort_by_key(|s| s.kind);

        let mut has_body_chunks = false;
        let mut has_fine_dense = false;
        for pair in sorted.windows(2) {
            if pair[0].kind == pair[1].kind {
                return Err(SrkVerifyError::UnsortedOrDuplicateSection {
                    prev: pair[0].kind,
                    curr: pair[1].kind,
                });
            }
        }
        for s in &sorted {
            if s.flags != 0 {
                return Err(SrkVerifyError::NonZeroSectionFlags {
                    kind: s.kind,
                    flags: s.flags,
                });
            }
            match s.kind {
                SectionKind::TombstoneBitset => {
                    let min_bytes = u64::from(meta.num_docs).div_ceil(8);
                    if s.elem_count != u64::from(meta.num_docs)
                        || (s.payload.len() as u64) < min_bytes
                    {
                        return Err(SrkVerifyError::InvalidTombstoneSection {
                            elem_count: s.elem_count,
                            byte_len: s.payload.len() as u64,
                            num_docs: meta.num_docs,
                        });
                    }
                }
                SectionKind::BodyChunks => has_body_chunks = true,
                SectionKind::DenseFine => has_fine_dense = true,
                _ => {}
            }
        }

        if meta.flags.has_body_chunks() != has_body_chunks {
            return Err(SrkVerifyError::FlagSectionMismatch {
                flag: "HAS_BODY_CHUNKS",
                kind: SectionKind::BodyChunks,
                flag_set: meta.flags.has_body_chunks(),
                section_present: has_body_chunks,
            });
        }
        if meta.flags.has_fine_dense() != has_fine_dense {
            return Err(SrkVerifyError::FlagSectionMismatch {
                flag: "HAS_FINE_DENSE",
                kind: SectionKind::DenseFine,
                flag_set: meta.flags.has_fine_dense(),
                section_present: has_fine_dense,
            });
        }

        let section_count = sorted.len() as u16;
        let section_dir_off = SRK_HEADER_LEN;
        let dir_byte_len = u64::from(section_count) * SRK_SECTION_ENTRY_LEN;
        let mut cursor = align_up(section_dir_off + dir_byte_len, SRK_ALIGN);

        let mut offsets = Vec::with_capacity(sorted.len());
        let mut crcs = Vec::with_capacity(sorted.len());
        for s in &sorted {
            offsets.push(cursor);
            crcs.push(crc32c(&s.payload));
            let next = cursor.checked_add(s.payload.len() as u64).ok_or(
                SrkVerifyError::SectionOutOfBounds {
                    kind: s.kind,
                    offset: cursor,
                    byte_len: s.payload.len() as u64,
                    body_end: u64::MAX,
                },
            )?;
            cursor = align_up(next, SRK_ALIGN);
        }

        let body_end = cursor;
        let file_byte_len = body_end + 32;
        let mut out = vec![0u8; usize::try_from(file_byte_len).unwrap_or(0)];

        out[0x00..0x08].copy_from_slice(&SRK_MAGIC);
        out[0x08..0x0A].copy_from_slice(&SRK_VERSION.to_le_bytes());
        out[0x0A..0x0C].copy_from_slice(&meta.flags.bits().to_le_bytes());
        out[0x0C..0x10].copy_from_slice(&meta.num_docs.to_le_bytes());
        out[0x10..0x12].copy_from_slice(&meta.dense_dim.to_le_bytes());
        out[0x12] = meta.dense_quant.as_u8();
        out[0x13] = 0;
        out[0x14..0x1C].copy_from_slice(&meta.model_id_hash.to_le_bytes());
        out[0x1C..0x1E].copy_from_slice(&section_count.to_le_bytes());
        out[0x1E..0x20].copy_from_slice(&meta.generation_id.to_le_bytes());
        out[0x20..0x28].copy_from_slice(&section_dir_off.to_le_bytes());
        out[0x28..0x30].copy_from_slice(&file_byte_len.to_le_bytes());
        out[0x30..0x38].copy_from_slice(&meta.pack_id_hash.to_le_bytes());

        for (i, s) in sorted.iter().enumerate() {
            let entry_off = (section_dir_off + (i as u64) * SRK_SECTION_ENTRY_LEN) as usize;
            out[entry_off..entry_off + 2].copy_from_slice(&s.kind.as_u16().to_le_bytes());
            out[entry_off + 2..entry_off + 4].copy_from_slice(&s.flags.to_le_bytes());
            out[entry_off + 4..entry_off + 8].copy_from_slice(&crcs[i].to_le_bytes());
            out[entry_off + 8..entry_off + 16].copy_from_slice(&offsets[i].to_le_bytes());
            out[entry_off + 16..entry_off + 24]
                .copy_from_slice(&(s.payload.len() as u64).to_le_bytes());
            out[entry_off + 24..entry_off + 32].copy_from_slice(&s.elem_count.to_le_bytes());
        }

        for (i, s) in sorted.iter().enumerate() {
            let start = offsets[i] as usize;
            let end = start + s.payload.len();
            out[start..end].copy_from_slice(&s.payload);
        }

        let body_end_usize = body_end as usize;
        let digest = blake3_hash(&out[..body_end_usize]);
        out[body_end_usize..body_end_usize + 32].copy_from_slice(&digest);

        Ok(out)
    }
}

/// Encodes a 64-byte padded tombstone bitset (Section 3.2 Kind 1).
pub fn encode_tombstone_bitset(
    num_docs: u32,
    deleted_ids: &[u32],
) -> Result<Vec<u8>, SrkVerifyError> {
    if num_docs == 0 || num_docs > SRK_MAX_DOCS {
        return Err(SrkVerifyError::InvalidNumDocs(num_docs));
    }
    let raw_bytes = u64::from(num_docs).div_ceil(8);
    let padded_bytes = align_up(raw_bytes, SRK_ALIGN) as usize;
    let mut bitset = vec![0u8; padded_bytes];
    for &doc_id in deleted_ids {
        if doc_id >= num_docs {
            return Err(SrkVerifyError::DocIdOutOfRange {
                local_doc_id: doc_id,
                num_docs,
            });
        }
        let byte_idx = (doc_id / 8) as usize;
        let bit_idx = doc_id % 8;
        if let Some(byte) = bitset.get_mut(byte_idx) {
            *byte |= 1u8 << bit_idx;
        }
    }
    Ok(bitset)
}

#[inline]
const fn align_up(val: u64, align: u64) -> u64 {
    let rem = val.rem_euclid(align);
    if rem == 0 { val } else { val + (align - rem) }
}
