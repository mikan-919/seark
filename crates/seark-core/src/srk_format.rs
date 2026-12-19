use core::fmt;

use crate::checked_slice::{CheckedSlice, SliceBoundsError};
use crate::hash::{blake3_hash, crc32c};

pub const SRK_MAGIC: [u8; 8] = *b"SRKIDX\0\0";
pub const SRK_VERSION: u16 = 1;
pub const SRK_ALIGN: u64 = 64;
pub const SRK_HEADER_LEN: u64 = 64;
pub const SRK_FOOTER_LEN: u64 = 32;
pub const SRK_MIN_FILE_LEN: u64 = 96;
pub const SRK_MAX_DOCS: u32 = 1 << 28;
pub const SRK_MAX_SECTIONS: usize = 16;
pub const SRK_SECTION_ENTRY_LEN: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SrkFlags(u16);

impl SrkFlags {
    pub const EMPTY: Self = Self(0);
    pub const HAS_FINE_DENSE: u16 = 1 << 0;
    pub const HAS_IVF: u16 = 1 << 1;
    pub const HAS_BODY_CHUNKS: u16 = 1 << 2;
    pub const IS_DELTA: u16 = 1 << 3;
    pub const UNIT_NORM_DENSE: u16 = 1 << 4;
    pub const ALL_KNOWN: u16 = 0x001F;

    pub const fn from_bits(bits: u16) -> Option<Self> {
        if bits & !Self::ALL_KNOWN == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[must_use]
    pub const fn has_fine_dense(self) -> bool {
        self.0 & Self::HAS_FINE_DENSE != 0
    }

    #[must_use]
    pub const fn has_ivf(self) -> bool {
        self.0 & Self::HAS_IVF != 0
    }

    #[must_use]
    pub const fn has_body_chunks(self) -> bool {
        self.0 & Self::HAS_BODY_CHUNKS != 0
    }

    #[must_use]
    pub const fn is_delta(self) -> bool {
        self.0 & Self::IS_DELTA != 0
    }

    #[must_use]
    pub const fn unit_norm_dense(self) -> bool {
        self.0 & Self::UNIT_NORM_DENSE != 0
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenseQuant {
    Binary1b = 0,
    RaBitQ = 1,
    Sq4 = 2,
    Sq8 = 3,
}

impl DenseQuant {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Binary1b),
            1 => Some(Self::RaBitQ),
            2 => Some(Self::Sq4),
            3 => Some(Self::Sq8),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SectionKind {
    TombstoneBitset = 1,
    DenseCoarse = 2,
    DenseFine = 3,
    SparseInverted = 4,
    IdentifierInverted = 5,
    CompactMetadata = 6,
    BodyChunks = 7,
}

impl SectionKind {
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::TombstoneBitset),
            2 => Some(Self::DenseCoarse),
            3 => Some(Self::DenseFine),
            4 => Some(Self::SparseInverted),
            5 => Some(Self::IdentifierInverted),
            6 => Some(Self::CompactMetadata),
            7 => Some(Self::BodyChunks),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrkHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub flags: SrkFlags,
    pub num_docs: u32,
    pub dense_dim: u16,
    pub dense_quant: DenseQuant,
    pub reserved0: u8,
    pub model_id_hash: u64,
    pub section_count: u16,
    pub generation_id: u16,
    pub section_dir_off: u64,
    pub file_byte_len: u64,
    pub pack_id_hash: u64,
    pub reserved_ext: [u8; 8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionEntry {
    pub kind: SectionKind,
    pub flags: u16,
    pub crc32c: u32,
    pub offset: u64,
    pub byte_len: u64,
    pub elem_count: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SrkVerifyError {
    FileTooSmall {
        actual: u64,
        min: u64,
    },
    Bounds(SliceBoundsError),
    BadMagic([u8; 8]),
    UnsupportedVersion(u16),
    UnknownFlags(u16),
    InvalidNumDocs(u32),
    InvalidDenseDim(u16),
    InvalidDenseQuant(u8),
    NonZeroReserved0(u8),
    NonZeroReservedExt([u8; 8]),
    InvalidSectionCount(u16),
    InvalidGenerationId {
        is_delta: bool,
        generation_id: u16,
    },
    UnalignedSectionDir(u64),
    SectionDirOutOfBounds {
        off: u64,
        len: u64,
        body_end: u64,
    },
    FileLengthMismatch {
        header: u64,
        actual: u64,
    },
    UnknownSectionKind(u16),
    NonZeroSectionFlags {
        kind: SectionKind,
        flags: u16,
    },
    UnsortedOrDuplicateSection {
        prev: SectionKind,
        curr: SectionKind,
    },
    UnalignedSectionOffset {
        kind: SectionKind,
        offset: u64,
    },
    SectionOutOfBounds {
        kind: SectionKind,
        offset: u64,
        byte_len: u64,
        body_end: u64,
    },
    OverlappingRegions {
        a_start: u64,
        a_end: u64,
        b_start: u64,
        b_end: u64,
    },
    FlagSectionMismatch {
        flag: &'static str,
        kind: SectionKind,
        flag_set: bool,
        section_present: bool,
    },
    InvalidTombstoneSection {
        elem_count: u64,
        byte_len: u64,
        num_docs: u32,
    },
    SectionCrcMismatch {
        kind: SectionKind,
        expected: u32,
        actual: u32,
    },
    FooterBlake3Mismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    DocIdOutOfRange {
        local_doc_id: u32,
        num_docs: u32,
    },
}

impl From<SliceBoundsError> for SrkVerifyError {
    fn from(err: SliceBoundsError) -> Self {
        Self::Bounds(err)
    }
}

impl fmt::Display for SrkVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SrkVerifyError {}

const PLACEHOLDER_ENTRY: SectionEntry = SectionEntry {
    kind: SectionKind::TombstoneBitset,
    flags: 0,
    crc32c: 0,
    offset: 0,
    byte_len: 0,
    elem_count: 0,
};

#[derive(Clone, Copy, Debug)]
pub struct SrkView<'a> {
    buf: CheckedSlice<'a>,
    header: SrkHeader,
    sections: [SectionEntry; SRK_MAX_SECTIONS],
    section_count: usize,
    footer_blake3: [u8; 32],
}

#[inline]
fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

/// Validates Section Directory alignment and extent inside `[SRK_HEADER_LEN .. actual_len - SRK_FOOTER_LEN]`.
/// Returns `(body_end, dir_byte_len, dir_end)`.
#[inline]
pub const fn validate_section_dir_bounds(
    section_dir_off: u64,
    section_count: u16,
    actual_len: u64,
) -> Result<(u64, u64, u64), SrkVerifyError> {
    if actual_len < SRK_MIN_FILE_LEN {
        return Err(SrkVerifyError::FileTooSmall {
            actual: actual_len,
            min: SRK_MIN_FILE_LEN,
        });
    }
    if section_count == 0 || (section_count as usize) > SRK_MAX_SECTIONS {
        return Err(SrkVerifyError::InvalidSectionCount(section_count));
    }
    if section_dir_off < SRK_HEADER_LEN || (section_dir_off & (SRK_ALIGN - 1)) != 0 {
        return Err(SrkVerifyError::UnalignedSectionDir(section_dir_off));
    }
    let body_end = actual_len - SRK_FOOTER_LEN;
    let dir_byte_len = (section_count as u64) << 5;
    let Some(dir_end) = section_dir_off.checked_add(dir_byte_len) else {
        return Err(SrkVerifyError::SectionDirOutOfBounds {
            off: section_dir_off,
            len: dir_byte_len,
            body_end,
        });
    };
    if dir_end > body_end {
        return Err(SrkVerifyError::SectionDirOutOfBounds {
            off: section_dir_off,
            len: dir_byte_len,
            body_end,
        });
    }
    Ok((body_end, dir_byte_len, dir_end))
}

impl<'a> SrkView<'a> {
    /// P1 structural validation in O(section_count) without scanning full payloads.
    pub fn parse_structural(raw: &'a [u8]) -> Result<Self, SrkVerifyError> {
        let actual_len = raw.len() as u64;
        if actual_len < SRK_MIN_FILE_LEN {
            return Err(SrkVerifyError::FileTooSmall {
                actual: actual_len,
                min: SRK_MIN_FILE_LEN,
            });
        }

        let buf = CheckedSlice::new(raw);

        let magic_u64 = buf.read_u64_le(0x00)?;
        let magic = magic_u64.to_le_bytes();
        if magic_u64 != u64::from_le_bytes(SRK_MAGIC) {
            return Err(SrkVerifyError::BadMagic(magic));
        }

        let version = buf.read_u16_le(0x08)?;
        if version != SRK_VERSION {
            return Err(SrkVerifyError::UnsupportedVersion(version));
        }

        let flags_raw = buf.read_u16_le(0x0A)?;
        let flags =
            SrkFlags::from_bits(flags_raw).ok_or(SrkVerifyError::UnknownFlags(flags_raw))?;

        let num_docs = buf.read_u32_le(0x0C)?;
        if num_docs == 0 || num_docs > SRK_MAX_DOCS {
            return Err(SrkVerifyError::InvalidNumDocs(num_docs));
        }

        let dense_dim = buf.read_u16_le(0x10)?;
        if !(64..=4096).contains(&dense_dim) || (dense_dim & 63) != 0 {
            return Err(SrkVerifyError::InvalidDenseDim(dense_dim));
        }

        let dense_quant_raw = buf.read_u8(0x12)?;
        let dense_quant = DenseQuant::from_u8(dense_quant_raw)
            .ok_or(SrkVerifyError::InvalidDenseQuant(dense_quant_raw))?;

        let reserved0 = buf.read_u8(0x13)?;
        if reserved0 != 0 {
            return Err(SrkVerifyError::NonZeroReserved0(reserved0));
        }

        let model_id_hash = buf.read_u64_le(0x14)?;

        let section_count = buf.read_u16_le(0x1C)?;
        if section_count == 0 || usize::from(section_count) > SRK_MAX_SECTIONS {
            return Err(SrkVerifyError::InvalidSectionCount(section_count));
        }

        let generation_id = buf.read_u16_le(0x1E)?;
        if (!flags.is_delta() && generation_id != 0) || (flags.is_delta() && generation_id == 0) {
            return Err(SrkVerifyError::InvalidGenerationId {
                is_delta: flags.is_delta(),
                generation_id,
            });
        }

        let section_dir_off = buf.read_u64_le(0x20)?;
        if section_dir_off < SRK_HEADER_LEN || (section_dir_off & (SRK_ALIGN - 1)) != 0 {
            return Err(SrkVerifyError::UnalignedSectionDir(section_dir_off));
        }

        let file_byte_len = buf.read_u64_le(0x28)?;
        if file_byte_len != actual_len || file_byte_len < SRK_MIN_FILE_LEN {
            return Err(SrkVerifyError::FileLengthMismatch {
                header: file_byte_len,
                actual: actual_len,
            });
        }

        let pack_id_hash = buf.read_u64_le(0x30)?;

        let reserved_ext_u64 = buf.read_u64_le(0x38)?;
        let reserved_ext = reserved_ext_u64.to_le_bytes();
        if reserved_ext_u64 != 0 {
            return Err(SrkVerifyError::NonZeroReservedExt(reserved_ext));
        }

        let (body_end, dir_byte_len, dir_end) =
            validate_section_dir_bounds(section_dir_off, section_count, actual_len)?;

        let header = SrkHeader {
            magic,
            version,
            flags,
            num_docs,
            dense_dim,
            dense_quant,
            reserved0,
            model_id_hash,
            section_count,
            generation_id,
            section_dir_off,
            file_byte_len,
            pack_id_hash,
            reserved_ext,
        };

        let mut sections = [PLACEHOLDER_ENTRY; SRK_MAX_SECTIONS];
        let count_usize = usize::from(section_count);
        let mut prev_kind: Option<SectionKind> = None;
        let mut has_body_chunks = false;
        let mut has_fine_dense = false;

        let mut i = 0usize;
        while i < count_usize {
            let entry_off = section_dir_off.checked_add((i as u64) << 5).ok_or(
                SrkVerifyError::SectionDirOutOfBounds {
                    off: section_dir_off,
                    len: dir_byte_len,
                    body_end,
                },
            )?;

            let kind_raw = buf.read_u16_le(entry_off)?;
            let kind = SectionKind::from_u16(kind_raw)
                .ok_or(SrkVerifyError::UnknownSectionKind(kind_raw))?;

            if let Some(prev) = prev_kind
                && curr_is_not_after(prev, kind)
            {
                return Err(SrkVerifyError::UnsortedOrDuplicateSection { prev, curr: kind });
            }
            prev_kind = Some(kind);

            let entry_flags = buf.read_u16_le(entry_off + 0x02)?;
            if entry_flags != 0 {
                return Err(SrkVerifyError::NonZeroSectionFlags {
                    kind,
                    flags: entry_flags,
                });
            }

            let entry_crc32c = buf.read_u32_le(entry_off + 0x04)?;
            let offset = buf.read_u64_le(entry_off + 0x08)?;
            let byte_len = buf.read_u64_le(entry_off + 0x10)?;
            let elem_count = buf.read_u64_le(entry_off + 0x18)?;

            if offset < SRK_HEADER_LEN || (offset & (SRK_ALIGN - 1)) != 0 {
                return Err(SrkVerifyError::UnalignedSectionOffset { kind, offset });
            }

            let end = offset
                .checked_add(byte_len)
                .ok_or(SrkVerifyError::SectionOutOfBounds {
                    kind,
                    offset,
                    byte_len,
                    body_end,
                })?;
            if end > body_end {
                return Err(SrkVerifyError::SectionOutOfBounds {
                    kind,
                    offset,
                    byte_len,
                    body_end,
                });
            }

            if ranges_overlap(section_dir_off, dir_end, offset, end) {
                return Err(SrkVerifyError::OverlappingRegions {
                    a_start: section_dir_off,
                    a_end: dir_end,
                    b_start: offset,
                    b_end: end,
                });
            }

            match kind {
                SectionKind::TombstoneBitset => {
                    let min_bytes = (u64::from(num_docs) + 7) >> 3;
                    if elem_count != u64::from(num_docs) || byte_len < min_bytes {
                        return Err(SrkVerifyError::InvalidTombstoneSection {
                            elem_count,
                            byte_len,
                            num_docs,
                        });
                    }
                }
                SectionKind::BodyChunks => has_body_chunks = true,
                SectionKind::DenseFine => has_fine_dense = true,
                _ => {}
            }

            sections[i] = SectionEntry {
                kind,
                flags: entry_flags,
                crc32c: entry_crc32c,
                offset,
                byte_len,
                elem_count,
            };
            i += 1;
        }

        // Pairwise non-overlap across all section entries.
        let mut a_idx = 0usize;
        while a_idx < count_usize {
            let a_start = sections[a_idx].offset;
            let a_end = a_start + sections[a_idx].byte_len;
            let mut b_idx = a_idx + 1;
            while b_idx < count_usize {
                let b_start = sections[b_idx].offset;
                let b_end = b_start + sections[b_idx].byte_len;
                if ranges_overlap(a_start, a_end, b_start, b_end) {
                    return Err(SrkVerifyError::OverlappingRegions {
                        a_start,
                        a_end,
                        b_start,
                        b_end,
                    });
                }
                b_idx += 1;
            }
            a_idx += 1;
        }

        if flags.has_body_chunks() != has_body_chunks {
            return Err(SrkVerifyError::FlagSectionMismatch {
                flag: "HAS_BODY_CHUNKS",
                kind: SectionKind::BodyChunks,
                flag_set: flags.has_body_chunks(),
                section_present: has_body_chunks,
            });
        }
        if flags.has_fine_dense() != has_fine_dense {
            return Err(SrkVerifyError::FlagSectionMismatch {
                flag: "HAS_FINE_DENSE",
                kind: SectionKind::DenseFine,
                flag_set: flags.has_fine_dense(),
                section_present: has_fine_dense,
            });
        }

        let footer_blake3 = buf.read_bytes32(body_end)?;

        Ok(Self {
            buf,
            header,
            sections,
            section_count: count_usize,
            footer_blake3,
        })
    }

    pub fn verify_integrity(&self) -> Result<(), SrkVerifyError> {
        let body_end = self.header.file_byte_len - SRK_FOOTER_LEN;
        let body = self.buf.subslice(0, body_end)?;
        let actual_b3 = blake3_hash(body.as_bytes());
        if actual_b3 != self.footer_blake3 {
            return Err(SrkVerifyError::FooterBlake3Mismatch {
                expected: self.footer_blake3,
                actual: actual_b3,
            });
        }

        for entry in self.sections() {
            let slice = self.buf.subslice(entry.offset, entry.byte_len)?;
            let actual_crc = crc32c(slice.as_bytes());
            if actual_crc != entry.crc32c {
                return Err(SrkVerifyError::SectionCrcMismatch {
                    kind: entry.kind,
                    expected: entry.crc32c,
                    actual: actual_crc,
                });
            }
        }
        Ok(())
    }

    pub fn parse(raw: &'a [u8]) -> Result<Self, SrkVerifyError> {
        let view = Self::parse_structural(raw)?;
        view.verify_integrity()?;
        Ok(view)
    }

    #[must_use]
    pub const fn header(&self) -> &SrkHeader {
        &self.header
    }

    #[must_use]
    pub fn sections(&self) -> &[SectionEntry] {
        self.sections.get(..self.section_count).unwrap_or(&[])
    }

    #[must_use]
    pub fn section_entry(&self, kind: SectionKind) -> Option<&SectionEntry> {
        self.sections().iter().find(|e| e.kind == kind)
    }

    pub fn section_slice(
        &self,
        kind: SectionKind,
    ) -> Result<Option<CheckedSlice<'a>>, SrkVerifyError> {
        match self.section_entry(kind) {
            Some(entry) => Ok(Some(self.buf.subslice(entry.offset, entry.byte_len)?)),
            None => Ok(None),
        }
    }

    #[must_use]
    pub const fn footer_blake3(&self) -> [u8; 32] {
        self.footer_blake3
    }

    pub fn initial_tombstone_is_deleted(&self, local_doc_id: u32) -> Result<bool, SrkVerifyError> {
        if local_doc_id >= self.header.num_docs {
            return Err(SrkVerifyError::DocIdOutOfRange {
                local_doc_id,
                num_docs: self.header.num_docs,
            });
        }
        let Some(bitset) = self.section_slice(SectionKind::TombstoneBitset)? else {
            return Ok(false);
        };
        let byte_idx = u64::from(local_doc_id / 8);
        let bit_idx = local_doc_id % 8;
        let byte = bitset.read_u8(byte_idx)?;
        Ok((byte & (1u8 << bit_idx)) != 0)
    }
}

#[inline]
const fn curr_is_not_after(prev: SectionKind, curr: SectionKind) -> bool {
    (curr as u16) <= (prev as u16)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(3)]
    fn prove_p1_parse_structural_never_panics_and_bounds_hold() {
        let mut buf: [u8; 160] = kani::any();
        // Stamp concrete magic/version + fixed directory offset 64 without loops or `copy_from_slice`
        // so CBMC requires zero loop unrolling on initialization and `#[kani::unwind(3)]` bounds
        // `take(count_usize)` strictly to `section_count <= 2`.
        buf[0] = b'S';
        buf[1] = b'R';
        buf[2] = b'K';
        buf[3] = b'I';
        buf[4] = b'D';
        buf[5] = b'X';
        buf[6] = 0;
        buf[7] = 0;
        buf[8] = 1;
        buf[9] = 0;
        buf[0x20] = 64;
        buf[0x21] = 0;
        buf[0x22] = 0;
        buf[0x23] = 0;
        buf[0x24] = 0;
        buf[0x25] = 0;
        buf[0x26] = 0;
        buf[0x27] = 0;
        kani::assume(u16::from_le_bytes([buf[0x1C], buf[0x1D]]) <= 2);

        if let Ok(view) = SrkView::parse_structural(&buf) {
            let hdr = view.header();
            assert!(hdr.file_byte_len == 160);
            let count = usize::from(hdr.section_count);
            assert!(count >= 1 && count <= 2);
            let e0 = view.sections()[0];
            assert!(e0.offset >= SRK_HEADER_LEN && e0.offset.is_multiple_of(SRK_ALIGN));
            assert!(e0.offset + e0.byte_len <= 160 - SRK_FOOTER_LEN);
            if count == 2 {
                let e1 = view.sections()[1];
                assert!(e1.offset >= SRK_HEADER_LEN && e1.offset.is_multiple_of(SRK_ALIGN));
                assert!(e1.offset + e1.byte_len <= 160 - SRK_FOOTER_LEN);
                assert!(!ranges_overlap(
                    e0.offset,
                    e0.offset + e0.byte_len,
                    e1.offset,
                    e1.offset + e1.byte_len
                ));
            }
        }
    }

    #[kani::proof]
    fn prove_p1_invalid_dir_offset_and_short_files_rejected() {
        let dir_off: u64 = kani::any();
        let sec_cnt: u16 = kani::any();
        let file_len: u64 = kani::any();

        match validate_section_dir_bounds(dir_off, sec_cnt, file_len) {
            Ok((body_end, dir_byte_len, dir_end)) => {
                assert!(file_len >= SRK_MIN_FILE_LEN);
                assert!(sec_cnt >= 1 && usize::from(sec_cnt) <= SRK_MAX_SECTIONS);
                assert!(dir_off >= SRK_HEADER_LEN && (dir_off & (SRK_ALIGN - 1)) == 0);
                assert_eq!(body_end, file_len - SRK_FOOTER_LEN);
                assert_eq!(dir_byte_len, u64::from(sec_cnt) * SRK_SECTION_ENTRY_LEN);
                assert!(dir_end <= body_end);
            }
            Err(_) => {}
        }

        let tiny_buf = [0u8; 95];
        assert!(SrkView::parse_structural(&tiny_buf[..0]).is_err());
        assert!(SrkView::parse_structural(&tiny_buf[..63]).is_err());
        assert!(SrkView::parse_structural(&tiny_buf[..64]).is_err());
        assert!(SrkView::parse_structural(&tiny_buf[..95]).is_err());
    }

    #[kani::proof]
    fn prove_p1_arbitrary_two_sections_non_overlap() {
        let a_off: u64 = kani::any();
        let a_len: u64 = kani::any();
        let b_off: u64 = kani::any();
        let b_len: u64 = kani::any();
        let body_end: u64 = kani::any();

        let (Some(a_end), Some(b_end)) = (a_off.checked_add(a_len), b_off.checked_add(b_len))
        else {
            return;
        };
        if a_end > body_end || b_end > body_end {
            return;
        }
        if !ranges_overlap(a_off, a_end, b_off, b_end) {
            assert!(a_end <= b_off || b_end <= a_off);
        } else {
            assert!(a_off < b_end && b_off < a_end);
        }
    }
}
