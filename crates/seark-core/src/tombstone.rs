use core::fmt;

use crate::checked_slice::{CheckedSlice, SliceBoundsError};
use crate::hash::blake3_hash;
use crate::srk_format::SRK_MAX_DOCS;

pub const TOMBS_MAGIC: [u8; 8] = *b"SRKTOMB\0";
pub const TOMBS_VERSION: u16 = 1;
pub const TOMBS_HEADER_LEN: u64 = 32;
pub const TOMBS_DIR_ENTRY_LEN: u64 = 16;
pub const TOMBS_FOOTER_LEN: u64 = 32;
pub const TOMBS_MIN_FILE_LEN: u64 = TOMBS_HEADER_LEN + TOMBS_FOOTER_LEN;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DocRef {
    pub gen_id: u16,
    pub local_doc_id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LiveDocRef(DocRef);

impl LiveDocRef {
    #[must_use]
    pub const fn get(self) -> DocRef {
        self.0
    }

    #[cfg(test)]
    pub(crate) const fn from_unchecked_for_test(doc: DocRef) -> Self {
        Self(doc)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayStats {
    pub base_docs: u64,
    pub delta_docs: u64,
    pub total_docs: u64,
    pub deleted_docs: u64,
    pub live_docs: u64,
    pub compaction_needed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TombstoneError {
    FileTooSmall {
        actual: u64,
        min: u64,
    },
    Bounds(SliceBoundsError),
    BadMagic([u8; 8]),
    UnsupportedVersion(u16),
    NonZeroReserved(u32),
    NonZeroPad {
        gen_id: u16,
        pad: u16,
    },
    InvalidNumDocs {
        gen_id: u16,
        num_docs: u32,
    },
    UnsortedOrDuplicateGen {
        prev: u16,
        curr: u16,
    },
    DirOutOfBounds {
        end: u64,
        body_end: u64,
    },
    BitsetOutOfBounds {
        gen_id: u16,
        offset: u32,
        byte_len: u32,
        dir_end: u64,
        body_end: u64,
    },
    BitsetTooSmall {
        gen_id: u16,
        byte_len: u32,
        num_docs: u32,
    },
    OverlappingBitsets {
        gen_a: u16,
        gen_b: u16,
    },
    FooterBlake3Mismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    PackIdMismatch {
        expected: u64,
        actual: u64,
    },
    MissingBaseGeneration,
    DuplicatePackGeneration(u16),
    NumDocsMismatch {
        gen_id: u16,
        pack_docs: u32,
        tombs_docs: u32,
    },
    DocIdOutOfRange {
        gen_id: u16,
        local_doc_id: u32,
        num_docs: u32,
    },
}

impl From<SliceBoundsError> for TombstoneError {
    fn from(err: SliceBoundsError) -> Self {
        Self::Bounds(err)
    }
}

impl fmt::Display for TombstoneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TombstoneError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TombstoneGenEntry {
    pub gen_id: u16,
    pub num_docs: u32,
    pub bitset_off: u32,
    pub bitset_byte_len: u32,
}

#[derive(Clone, Debug)]
pub struct TombstoneFileView<'a> {
    buf: CheckedSlice<'a>,
    pack_id_hash: u64,
    tombstone_seq: u64,
    entries: Vec<TombstoneGenEntry>,
    footer_blake3: [u8; 32],
}

impl<'a> TombstoneFileView<'a> {
    pub fn parse(raw: &'a [u8]) -> Result<Self, TombstoneError> {
        let actual_len = raw.len() as u64;
        if actual_len < TOMBS_MIN_FILE_LEN {
            return Err(TombstoneError::FileTooSmall {
                actual: actual_len,
                min: TOMBS_MIN_FILE_LEN,
            });
        }

        let buf = CheckedSlice::new(raw);
        let magic = buf.read_array::<8>(0x00)?;
        if magic != TOMBS_MAGIC {
            return Err(TombstoneError::BadMagic(magic));
        }

        let version = buf.read_u16_le(0x08)?;
        if version != TOMBS_VERSION {
            return Err(TombstoneError::UnsupportedVersion(version));
        }

        let gen_count = buf.read_u16_le(0x0A)?;
        let reserved = buf.read_u32_le(0x0C)?;
        if reserved != 0 {
            return Err(TombstoneError::NonZeroReserved(reserved));
        }

        let pack_id_hash = buf.read_u64_le(0x10)?;
        let tombstone_seq = buf.read_u64_le(0x18)?;

        let body_end = actual_len - TOMBS_FOOTER_LEN;
        let dir_end = TOMBS_HEADER_LEN + u64::from(gen_count) * TOMBS_DIR_ENTRY_LEN;
        if dir_end > body_end {
            return Err(TombstoneError::DirOutOfBounds {
                end: dir_end,
                body_end,
            });
        }

        let mut entries = Vec::with_capacity(usize::from(gen_count));
        let mut prev_gen: Option<u16> = None;

        for i in 0..u64::from(gen_count) {
            let off = TOMBS_HEADER_LEN + i * TOMBS_DIR_ENTRY_LEN;
            let gen_id = buf.read_u16_le(off)?;
            let pad = buf.read_u16_le(off + 2)?;
            if pad != 0 {
                return Err(TombstoneError::NonZeroPad { gen_id, pad });
            }
            if let Some(prev) = prev_gen
                && gen_id <= prev
            {
                return Err(TombstoneError::UnsortedOrDuplicateGen { prev, curr: gen_id });
            }
            prev_gen = Some(gen_id);

            let num_docs = buf.read_u32_le(off + 4)?;
            if num_docs == 0 || num_docs > SRK_MAX_DOCS {
                return Err(TombstoneError::InvalidNumDocs { gen_id, num_docs });
            }

            let bitset_off = buf.read_u32_le(off + 8)?;
            let bitset_byte_len = buf.read_u32_le(off + 12)?;

            let min_bytes = u64::from(num_docs).div_ceil(8);
            if u64::from(bitset_byte_len) < min_bytes {
                return Err(TombstoneError::BitsetTooSmall {
                    gen_id,
                    byte_len: bitset_byte_len,
                    num_docs,
                });
            }

            let start = u64::from(bitset_off);
            let end = start.checked_add(u64::from(bitset_byte_len)).ok_or(
                TombstoneError::BitsetOutOfBounds {
                    gen_id,
                    offset: bitset_off,
                    byte_len: bitset_byte_len,
                    dir_end,
                    body_end,
                },
            )?;
            if start < dir_end || end > body_end {
                return Err(TombstoneError::BitsetOutOfBounds {
                    gen_id,
                    offset: bitset_off,
                    byte_len: bitset_byte_len,
                    dir_end,
                    body_end,
                });
            }

            entries.push(TombstoneGenEntry {
                gen_id,
                num_docs,
                bitset_off,
                bitset_byte_len,
            });
        }

        // Pairwise non-overlap across bitsets.
        for i in 0..entries.len() {
            let a_start = u64::from(entries[i].bitset_off);
            let a_end = a_start + u64::from(entries[i].bitset_byte_len);
            for b in entries.iter().skip(i + 1) {
                let b_start = u64::from(b.bitset_off);
                let b_end = b_start + u64::from(b.bitset_byte_len);
                if a_start < b_end && b_start < a_end {
                    return Err(TombstoneError::OverlappingBitsets {
                        gen_a: entries[i].gen_id,
                        gen_b: b.gen_id,
                    });
                }
            }
        }

        let footer_blake3 = buf.read_array::<32>(body_end)?;
        let body = buf.subslice(0, body_end)?;
        let actual_b3 = blake3_hash(body.as_bytes());
        if actual_b3 != footer_blake3 {
            return Err(TombstoneError::FooterBlake3Mismatch {
                expected: footer_blake3,
                actual: actual_b3,
            });
        }

        Ok(Self {
            buf,
            pack_id_hash,
            tombstone_seq,
            entries,
            footer_blake3,
        })
    }

    #[must_use]
    pub const fn pack_id_hash(&self) -> u64 {
        self.pack_id_hash
    }

    #[must_use]
    pub const fn tombstone_seq(&self) -> u64 {
        self.tombstone_seq
    }

    #[must_use]
    pub fn entries(&self) -> &[TombstoneGenEntry] {
        &self.entries
    }

    #[must_use]
    pub const fn footer_blake3(&self) -> [u8; 32] {
        self.footer_blake3
    }

    #[must_use]
    pub fn entry(&self, gen_id: u16) -> Option<&TombstoneGenEntry> {
        let mut idx = 0;
        while idx < self.entries.len() {
            if self.entries[idx].gen_id == gen_id {
                return Some(&self.entries[idx]);
            }
            idx += 1;
        }
        None
    }

    #[must_use]
    pub fn is_deleted(&self, gen_id: u16, local_doc_id: u32) -> bool {
        let Some(entry) = self.entry(gen_id) else {
            return false;
        };
        if local_doc_id >= entry.num_docs {
            return true;
        }
        let byte_off = u64::from(entry.bitset_off) + u64::from(local_doc_id / 8);
        let bit_idx = local_doc_id % 8;
        match self.buf.read_u8(byte_off) {
            Ok(byte) => (byte & (1u8 << bit_idx)) != 0,
            Err(_) => true,
        }
    }

    #[must_use]
    pub fn bitset_slice(&self, gen_id: u16) -> Option<CheckedSlice<'a>> {
        let entry = self.entry(gen_id)?;
        self.buf
            .subslice(
                u64::from(entry.bitset_off),
                u64::from(entry.bitset_byte_len),
            )
            .ok()
    }
}

#[derive(Clone, Debug)]
struct PendingGenTombstones {
    gen_id: u16,
    num_docs: u32,
    deleted: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct TombstoneFileBuilder {
    pack_id_hash: u64,
    tombstone_seq: u64,
    gens: Vec<PendingGenTombstones>,
}

impl TombstoneFileBuilder {
    #[must_use]
    pub fn new(pack_id_hash: u64, tombstone_seq: u64) -> Self {
        Self {
            pack_id_hash,
            tombstone_seq,
            gens: Vec::new(),
        }
    }

    pub fn add_generation(
        &mut self,
        gen_id: u16,
        num_docs: u32,
        deleted_ids: &[u32],
    ) -> Result<&mut Self, TombstoneError> {
        if num_docs == 0 || num_docs > SRK_MAX_DOCS {
            return Err(TombstoneError::InvalidNumDocs { gen_id, num_docs });
        }
        for &doc_id in deleted_ids {
            if doc_id >= num_docs {
                return Err(TombstoneError::DocIdOutOfRange {
                    gen_id,
                    local_doc_id: doc_id,
                    num_docs,
                });
            }
        }
        self.gens.push(PendingGenTombstones {
            gen_id,
            num_docs,
            deleted: deleted_ids.to_vec(),
        });
        Ok(self)
    }

    pub fn build(&self) -> Result<Vec<u8>, TombstoneError> {
        let mut sorted: Vec<&PendingGenTombstones> = self.gens.iter().collect();
        sorted.sort_by_key(|g| g.gen_id);
        for pair in sorted.windows(2) {
            if pair[0].gen_id == pair[1].gen_id {
                return Err(TombstoneError::UnsortedOrDuplicateGen {
                    prev: pair[0].gen_id,
                    curr: pair[1].gen_id,
                });
            }
        }

        let gen_count = u16::try_from(sorted.len()).unwrap_or(u16::MAX);
        let dir_end = TOMBS_HEADER_LEN + u64::from(gen_count) * TOMBS_DIR_ENTRY_LEN;

        let mut cursor = dir_end;
        let mut layout = Vec::with_capacity(sorted.len());
        for g in &sorted {
            let bitset_len = u64::from(g.num_docs).div_ceil(8);
            let off_u32 = u32::try_from(cursor).map_err(|_| TombstoneError::BitsetOutOfBounds {
                gen_id: g.gen_id,
                offset: u32::MAX,
                byte_len: bitset_len as u32,
                dir_end,
                body_end: u64::MAX,
            })?;
            let len_u32 =
                u32::try_from(bitset_len).map_err(|_| TombstoneError::BitsetOutOfBounds {
                    gen_id: g.gen_id,
                    offset: off_u32,
                    byte_len: u32::MAX,
                    dir_end,
                    body_end: u64::MAX,
                })?;
            layout.push((off_u32, len_u32));
            cursor += bitset_len;
        }

        let body_end = cursor;
        let file_len = body_end + TOMBS_FOOTER_LEN;
        let mut out = vec![0u8; file_len as usize];

        out[0x00..0x08].copy_from_slice(&TOMBS_MAGIC);
        out[0x08..0x0A].copy_from_slice(&TOMBS_VERSION.to_le_bytes());
        out[0x0A..0x0C].copy_from_slice(&gen_count.to_le_bytes());
        // reserved 0x0C..0x10 already zero
        out[0x10..0x18].copy_from_slice(&self.pack_id_hash.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&self.tombstone_seq.to_le_bytes());

        for (i, g) in sorted.iter().enumerate() {
            let off = (TOMBS_HEADER_LEN + (i as u64) * TOMBS_DIR_ENTRY_LEN) as usize;
            let (bitset_off, bitset_len) = layout[i];
            out[off..off + 2].copy_from_slice(&g.gen_id.to_le_bytes());
            // pad already zero
            out[off + 4..off + 8].copy_from_slice(&g.num_docs.to_le_bytes());
            out[off + 8..off + 12].copy_from_slice(&bitset_off.to_le_bytes());
            out[off + 12..off + 16].copy_from_slice(&bitset_len.to_le_bytes());

            let base = bitset_off as usize;
            for &doc_id in &g.deleted {
                let byte_idx = base + (doc_id / 8) as usize;
                let bit_idx = doc_id % 8;
                if let Some(byte) = out.get_mut(byte_idx) {
                    *byte |= 1u8 << bit_idx;
                }
            }
        }

        let body_end_usize = body_end as usize;
        let digest = blake3_hash(&out[..body_end_usize]);
        out[body_end_usize..body_end_usize + 32].copy_from_slice(&digest);
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PackGenLayer<'a> {
    pub gen_id: u16,
    pub num_docs: u32,
    pub pack_tombstones: Option<CheckedSlice<'a>>,
}

#[derive(Clone, Debug)]
pub struct OverlayTombstones<'a> {
    pack_id_hash: u64,
    layers: Vec<PackGenLayer<'a>>,
    sidecar: Option<TombstoneFileView<'a>>,
}

impl<'a> OverlayTombstones<'a> {
    pub fn new(
        pack_id_hash: u64,
        layers: Vec<PackGenLayer<'a>>,
        sidecar: Option<TombstoneFileView<'a>>,
    ) -> Result<Self, TombstoneError> {
        let mut sorted = layers;
        sorted.sort_by_key(|l| l.gen_id);

        if sorted.first().map(|l| l.gen_id) != Some(0) {
            return Err(TombstoneError::MissingBaseGeneration);
        }

        for pair in sorted.windows(2) {
            if pair[0].gen_id == pair[1].gen_id {
                return Err(TombstoneError::DuplicatePackGeneration(pair[0].gen_id));
            }
        }

        for l in &sorted {
            if l.num_docs == 0 || l.num_docs > SRK_MAX_DOCS {
                return Err(TombstoneError::InvalidNumDocs {
                    gen_id: l.gen_id,
                    num_docs: l.num_docs,
                });
            }
            if let Some(bs) = l.pack_tombstones {
                let min_bytes = u64::from(l.num_docs).div_ceil(8);
                if (bs.len() as u64) < min_bytes {
                    return Err(TombstoneError::BitsetTooSmall {
                        gen_id: l.gen_id,
                        byte_len: u32::try_from(bs.len()).unwrap_or(u32::MAX),
                        num_docs: l.num_docs,
                    });
                }
            }
        }

        if let Some(ref sc) = sidecar {
            if sc.pack_id_hash() != pack_id_hash {
                return Err(TombstoneError::PackIdMismatch {
                    expected: pack_id_hash,
                    actual: sc.pack_id_hash(),
                });
            }
            for entry in sc.entries() {
                if let Some(layer) = sorted.iter().find(|l| l.gen_id == entry.gen_id)
                    && layer.num_docs != entry.num_docs
                {
                    return Err(TombstoneError::NumDocsMismatch {
                        gen_id: entry.gen_id,
                        pack_docs: layer.num_docs,
                        tombs_docs: entry.num_docs,
                    });
                }
            }
        }

        Ok(Self {
            pack_id_hash,
            layers: sorted,
            sidecar,
        })
    }

    #[must_use]
    pub const fn pack_id_hash(&self) -> u64 {
        self.pack_id_hash
    }

    #[must_use]
    pub fn is_deleted(&self, doc: DocRef) -> bool {
        let mut idx = 0;
        let mut found = None;
        while idx < self.layers.len() {
            if self.layers[idx].gen_id == doc.gen_id {
                found = Some(&self.layers[idx]);
                break;
            }
            idx += 1;
        }
        let Some(layer) = found else {
            return true;
        };
        if doc.local_doc_id >= layer.num_docs {
            return true;
        }
        let byte_idx = u64::from(doc.local_doc_id / 8);
        let bit_mask = 1u8 << (doc.local_doc_id % 8);

        if let Some(pack_bs) = layer.pack_tombstones {
            let deleted_in_pack = match pack_bs.read_u8(byte_idx) {
                Ok(b) => (b & bit_mask) != 0,
                Err(_) => true,
            };
            if deleted_in_pack {
                return true;
            }
        }

        if let Some(ref sc) = self.sidecar
            && sc.is_deleted(doc.gen_id, doc.local_doc_id)
        {
            return true;
        }

        false
    }

    /// The ONLY constructor of `LiveDocRef`: returns `Some` iff `!self.is_deleted(doc)`.
    #[must_use]
    pub fn admit(&self, doc: DocRef) -> Option<LiveDocRef> {
        if self.is_deleted(doc) {
            None
        } else {
            Some(LiveDocRef(doc))
        }
    }

    /// Computes O(N/8) bitset POPCNT statistics and the exact Section 3.3 15% compaction predicate.
    #[must_use]
    pub fn stats(&self) -> OverlayStats {
        let mut base_docs = 0u64;
        let mut delta_docs = 0u64;
        let mut total_docs = 0u64;
        let mut deleted_docs = 0u64;

        for layer in &self.layers {
            let n = u64::from(layer.num_docs);
            total_docs = total_docs.saturating_add(n);
            if layer.gen_id == 0 {
                base_docs = base_docs.saturating_add(n);
            } else {
                delta_docs = delta_docs.saturating_add(n);
            }

            let sidecar_bs = self
                .sidecar
                .as_ref()
                .and_then(|sc| sc.bitset_slice(layer.gen_id));
            let full_bytes = n / 8;
            let rem_bits = n % 8;

            for byte_idx in 0..full_bytes {
                let b1 = layer
                    .pack_tombstones
                    .and_then(|s| s.read_u8(byte_idx).ok())
                    .unwrap_or(0);
                let b2 = sidecar_bs
                    .and_then(|s| s.read_u8(byte_idx).ok())
                    .unwrap_or(0);
                deleted_docs = deleted_docs.saturating_add(u64::from((b1 | b2).count_ones()));
            }
            if rem_bits > 0 {
                let mask = (1u8 << rem_bits) - 1;
                let b1 = layer
                    .pack_tombstones
                    .and_then(|s| s.read_u8(full_bytes).ok())
                    .unwrap_or(0);
                let b2 = sidecar_bs
                    .and_then(|s| s.read_u8(full_bytes).ok())
                    .unwrap_or(0);
                deleted_docs =
                    deleted_docs.saturating_add(u64::from(((b1 | b2) & mask).count_ones()));
            }
        }

        let deleted_over_15 =
            total_docs > 0 && u128::from(deleted_docs) * 100 > u128::from(total_docs) * 15;
        let delta_over_15 =
            base_docs > 0 && u128::from(delta_docs) * 100 > u128::from(base_docs) * 15;
        OverlayStats {
            base_docs,
            delta_docs,
            total_docs,
            deleted_docs,
            live_docs: total_docs.saturating_sub(deleted_docs),
            compaction_needed: deleted_over_15 || delta_over_15,
        }
    }

    /// Returns `true` when deleted ratio across active docs > 15% OR
    /// cumulative delta docs / base docs > 15% (exact integer cross-multiplication).
    #[must_use]
    pub fn compaction_needed(&self) -> bool {
        self.stats().compaction_needed
    }
}

#[cfg(kani)]
impl<'a> TombstoneFileView<'a> {
    fn from_validated_for_kani(
        buf: CheckedSlice<'a>,
        pack_id_hash: u64,
        entries: Vec<TombstoneGenEntry>,
    ) -> Self {
        Self {
            buf,
            pack_id_hash,
            tombstone_seq: 1,
            entries,
            footer_blake3: [0u8; 32],
        }
    }
}

#[cfg(kani)]
impl<'a> OverlayTombstones<'a> {
    fn from_validated_for_kani(
        pack_id_hash: u64,
        layers: Vec<PackGenLayer<'a>>,
        sidecar: Option<TombstoneFileView<'a>>,
    ) -> Self {
        Self {
            pack_id_hash,
            layers,
            sidecar,
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(4)]
    fn prove_p2_deleted_doc_never_admitted() {
        let base_pack: [u8; 2] = kani::any();
        let delta_pack: [u8; 2] = kani::any();
        let base_sc: [u8; 2] = kani::any();
        let delta_sc: [u8; 2] = kani::any();
        let mut sc_buf = [0u8; 4];
        sc_buf[0] = base_sc[0];
        sc_buf[1] = base_sc[1];
        sc_buf[2] = delta_sc[0];
        sc_buf[3] = delta_sc[1];

        let pack_id = 0x1234_5678_9ABC_DEF0u64;
        let layers = vec![
            PackGenLayer {
                gen_id: 0,
                num_docs: 16,
                pack_tombstones: Some(CheckedSlice::new(&base_pack)),
            },
            PackGenLayer {
                gen_id: 1,
                num_docs: 16,
                pack_tombstones: Some(CheckedSlice::new(&delta_pack)),
            },
        ];
        let sc_entries = vec![
            TombstoneGenEntry {
                gen_id: 0,
                num_docs: 16,
                bitset_off: 0,
                bitset_byte_len: 2,
            },
            TombstoneGenEntry {
                gen_id: 1,
                num_docs: 16,
                bitset_off: 2,
                bitset_byte_len: 2,
            },
        ];
        let sidecar = Some(TombstoneFileView::from_validated_for_kani(
            CheckedSlice::new(&sc_buf),
            pack_id,
            sc_entries,
        ));
        let overlay = OverlayTombstones::from_validated_for_kani(pack_id, layers, sidecar);

        let doc = DocRef {
            gen_id: kani::any(),
            local_doc_id: kani::any(),
        };
        if overlay.is_deleted(doc) {
            assert!(overlay.admit(doc).is_none());
        } else {
            let admitted = overlay.admit(doc);
            assert!(admitted.is_some());
            assert_eq!(admitted.unwrap().get(), doc);
        }
    }
}
