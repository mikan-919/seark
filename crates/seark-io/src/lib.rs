// SPDX-License-Identifier: MIT OR Apache-2.0
//! System I/O shell for `seark`: privilege-free atomic `ACTIVE_REV` pointer switching
//! and zero-copy verified pack bundle mounting.

#![forbid(unsafe_code)]

pub mod fetcher;
pub mod l2_providers;
pub mod memory_store;
pub mod registry;
pub mod rustdoc_ingest;
pub mod workspace_hints;
pub mod worktree_sync;

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use seark_core::srk_format::{SectionKind, SrkVerifyError, SrkView};
use seark_core::tombstone::{OverlayTombstones, PackGenLayer, TombstoneError, TombstoneFileView};
use seark_mmap::MappedBuffer;

/// File name of the atomic active-revision pointer inside a pack root directory.
pub const ACTIVE_REV_FILENAME: &str = "ACTIVE_REV";
const ACTIVE_REV_TMP_FILENAME: &str = "ACTIVE_REV.tmp";

/// Atomic active-revision pointer record (Section 5.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveRevRecord {
    pub rev: String,
    pub base_blake3_hex: String,
    pub catalog_epoch: u64,
}

impl ActiveRevRecord {
    /// Validates `rev` path-slug safety and `base_blake3_hex` format.
    pub fn validate(&self) -> io::Result<()> {
        validate_rev_slug(&self.rev)?;
        validate_blake3_hex(&self.base_blake3_hex)?;
        Ok(())
    }
}

/// Validates that `rev` is a safe path slug (1..=128 ASCII alphanumeric/`-`/`_`, no `/` `\` `..`).
pub fn validate_rev_slug(rev: &str) -> io::Result<()> {
    if rev.is_empty() || rev.len() > 128 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rev slug length must be in 1..=128",
        ));
    }
    if rev.contains("..") || rev.contains('/') || rev.contains('\\') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rev slug contains forbidden path characters",
        ));
    }
    if !rev
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rev slug must contain only ASCII alphanumeric, '-', or '_'",
        ));
    }
    Ok(())
}

/// Validates that `hex` is exactly 64 lowercase ASCII hexadecimal characters.
pub fn validate_blake3_hex(hex: &str) -> io::Result<()> {
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "base_blake3_hex must be 64 lowercase hex characters",
        ));
    }
    Ok(())
}

/// Writes `ACTIVE_REV.tmp`, fsyncs it, and atomically renames it to `ACTIVE_REV`.
pub fn write_active_rev_atomic(pack_root: &Path, record: &ActiveRevRecord) -> io::Result<()> {
    record.validate()?;
    fs::create_dir_all(pack_root)?;
    let tmp_path = pack_root.join(ACTIVE_REV_TMP_FILENAME);
    let final_path = pack_root.join(ACTIVE_REV_FILENAME);

    let payload = format!(
        "rev={}\nbase_blake3_hex={}\ncatalog_epoch={}\n",
        record.rev, record.base_blake3_hex, record.catalog_epoch
    );
    {
        let mut file = File::create(&tmp_path)?;
        file.write_all(payload.as_bytes())?;
        file.sync_all()?;
    }
    fs::rename(&tmp_path, &final_path)?;
    if let Ok(dir) = File::open(pack_root) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Reads and validates `ACTIVE_REV` from `pack_root`.
pub fn read_active_rev(pack_root: &Path) -> io::Result<ActiveRevRecord> {
    let path = pack_root.join(ACTIVE_REV_FILENAME);
    let content = fs::read_to_string(path)?;
    let mut rev: Option<String> = None;
    let mut base_blake3_hex: Option<String> = None;
    let mut catalog_epoch: Option<u64> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let (key, value) = line.split_once('=').ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "malformed ACTIVE_REV line")
        })?;
        match key {
            "rev" => {
                if rev.replace(value.to_owned()).is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate rev key in ACTIVE_REV",
                    ));
                }
            }
            "base_blake3_hex" => {
                if base_blake3_hex.replace(value.to_owned()).is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate base_blake3_hex key in ACTIVE_REV",
                    ));
                }
            }
            "catalog_epoch" => {
                let parsed = value.parse::<u64>().map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid catalog_epoch integer in ACTIVE_REV",
                    )
                })?;
                if catalog_epoch.replace(parsed).is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate catalog_epoch key in ACTIVE_REV",
                    ));
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unknown key in ACTIVE_REV",
                ));
            }
        }
    }

    let record = ActiveRevRecord {
        rev: rev.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing rev"))?,
        base_blake3_hex: base_blake3_hex
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing base_blake3_hex"))?,
        catalog_epoch: catalog_epoch
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing catalog_epoch"))?,
    };
    record.validate()?;
    Ok(record)
}

/// Marks a file read-only across Unix (`0444`) and Windows (`FILE_ATTRIBUTE_READONLY`).
pub fn set_file_readonly(path: &Path) -> io::Result<()> {
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_readonly(true);
    fs::set_permissions(path, perms)
}

/// Error returned while opening or verifying a `.srk` pack bundle.
#[derive(Debug)]
pub enum PackIoError {
    Io(io::Error),
    Srk(SrkVerifyError),
    Tombstone(TombstoneError),
    InvalidBaseGeneration(u16),
    BaseMarkedAsDelta,
    DeltaNotMarkedAsDelta(u16),
    NonAscendingDeltaGeneration { prev: u16, current: u16 },
    PackIdMismatch { expected: u64, actual: u64 },
    ModelIdMismatch { expected: u64, actual: u64 },
}

impl fmt::Display for PackIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Srk(e) => write!(f, "SRK verification error: {e}"),
            Self::Tombstone(e) => write!(f, "tombstone error: {e}"),
            Self::InvalidBaseGeneration(g) => {
                write!(f, "base pack must have generation_id == 0, got {g}")
            }
            Self::BaseMarkedAsDelta => write!(f, "base pack must not set IS_DELTA flag"),
            Self::DeltaNotMarkedAsDelta(g) => {
                write!(f, "delta generation {g} missing IS_DELTA flag")
            }
            Self::NonAscendingDeltaGeneration { prev, current } => write!(
                f,
                "delta generation_id must be strictly ascending: prev={prev}, current={current}"
            ),
            Self::PackIdMismatch { expected, actual } => {
                write!(
                    f,
                    "pack_id_hash mismatch: expected {expected:#018x}, got {actual:#018x}"
                )
            }
            Self::ModelIdMismatch { expected, actual } => {
                write!(
                    f,
                    "model_id_hash mismatch: expected {expected:#018x}, got {actual:#018x}"
                )
            }
        }
    }
}

impl std::error::Error for PackIoError {}

impl From<io::Error> for PackIoError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<SrkVerifyError> for PackIoError {
    fn from(value: SrkVerifyError) -> Self {
        Self::Srk(value)
    }
}

impl From<TombstoneError> for PackIoError {
    fn from(value: TombstoneError) -> Self {
        Self::Tombstone(value)
    }
}

/// Summary report returned after verifying a single `.srk` file or full pack bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleVerifyReport {
    pub pack_id_hash: u64,
    pub model_id_hash: u64,
    pub base_docs: u32,
    pub delta_count: usize,
    pub delta_docs: u64,
    pub deleted_docs: u64,
    pub live_docs: u64,
    pub compaction_needed: bool,
    pub elapsed_micros: u128,
}

/// Zero-copy mapped and verified `base.srk` + `delta-*.srk` + optional `tombstones.bin` bundle.
pub struct VerifiedPackBundle {
    base: MappedBuffer,
    deltas: Vec<MappedBuffer>,
    tombstones: Option<MappedBuffer>,
    report: BundleVerifyReport,
}

impl VerifiedPackBundle {
    /// Maps and performs full cryptographic (`BLAKE3` + `CRC32C`) and structural verification
    /// of `base.srk`, zero or more `delta-*.srk` files, and optional `tombstones.bin`.
    /// Intended for `seark verify` and post-download ingestion checks.
    pub fn open_and_verify(
        base_path: &Path,
        delta_paths: &[PathBuf],
        tombstones_path: Option<&Path>,
    ) -> Result<Self, PackIoError> {
        Self::open_internal(base_path, delta_paths, tombstones_path, true)
    }

    /// Cold-mounts an already-verified local `.srk` bundle in `< 1 ms` using zero-copy
    /// Copy-on-Write OS mappings, `O(section_count)` P1 structural bounds verification
    /// (`SrkView::parse_structural`), and `tombstones.bin` BLAKE3 verification.
    pub fn open_fast_mount(
        base_path: &Path,
        delta_paths: &[PathBuf],
        tombstones_path: Option<&Path>,
    ) -> Result<Self, PackIoError> {
        Self::open_internal(base_path, delta_paths, tombstones_path, false)
    }

    fn open_internal(
        base_path: &Path,
        delta_paths: &[PathBuf],
        tombstones_path: Option<&Path>,
        full_checksum: bool,
    ) -> Result<Self, PackIoError> {
        let start = Instant::now();
        let base = MappedBuffer::open_readonly_cow(base_path)?;
        let mut deltas = Vec::with_capacity(delta_paths.len());
        for path in delta_paths {
            deltas.push(MappedBuffer::open_readonly_cow(path)?);
        }
        let tombstones = match tombstones_path {
            Some(tb_path) => Some(MappedBuffer::open_readonly_cow(tb_path)?),
            None => None,
        };

        let report =
            verify_mapped_bundle(&base, &deltas, tombstones.as_ref(), start, full_checksum)?;
        Ok(Self {
            base,
            deltas,
            tombstones,
            report,
        })
    }

    /// Returns the verification report computed during mount.
    pub fn report(&self) -> &BundleVerifyReport {
        &self.report
    }

    /// Returns the mapped `base.srk` bytes.
    pub fn base_bytes(&self) -> &[u8] {
        self.base.as_slice()
    }

    /// Returns the mapped delta buffers in strictly ascending generation order.
    pub fn deltas(&self) -> &[MappedBuffer] {
        &self.deltas
    }

    /// Returns the mapped `tombstones.bin` bytes, if present.
    pub fn tombstone_bytes(&self) -> Option<&[u8]> {
        self.tombstones.as_ref().map(MappedBuffer::as_slice)
    }
}

fn verify_mapped_bundle(
    base: &MappedBuffer,
    deltas: &[MappedBuffer],
    tombstones: Option<&MappedBuffer>,
    start: Instant,
    full_checksum: bool,
) -> Result<BundleVerifyReport, PackIoError> {
    let base_view = if full_checksum {
        SrkView::parse(base.as_slice())?
    } else {
        SrkView::parse_structural(base.as_slice())?
    };
    let base_hdr = base_view.header();
    if base_hdr.generation_id != 0 {
        return Err(PackIoError::InvalidBaseGeneration(base_hdr.generation_id));
    }
    if base_hdr.flags.is_delta() {
        return Err(PackIoError::BaseMarkedAsDelta);
    }

    let pack_id_hash = base_hdr.pack_id_hash;
    let model_id_hash = base_hdr.model_id_hash;
    let base_docs = base_hdr.num_docs;

    let mut layers = Vec::with_capacity(1 + deltas.len());
    layers.push(PackGenLayer {
        gen_id: 0,
        num_docs: base_docs,
        pack_tombstones: base_view.section_slice(SectionKind::TombstoneBitset)?,
    });

    let mut prev_gen = 0u16;
    for delta_buf in deltas {
        let view = if full_checksum {
            SrkView::parse(delta_buf.as_slice())?
        } else {
            SrkView::parse_structural(delta_buf.as_slice())?
        };
        let hdr = view.header();
        if hdr.pack_id_hash != pack_id_hash {
            return Err(PackIoError::PackIdMismatch {
                expected: pack_id_hash,
                actual: hdr.pack_id_hash,
            });
        }
        if hdr.model_id_hash != model_id_hash {
            return Err(PackIoError::ModelIdMismatch {
                expected: model_id_hash,
                actual: hdr.model_id_hash,
            });
        }
        if !hdr.flags.is_delta() {
            return Err(PackIoError::DeltaNotMarkedAsDelta(hdr.generation_id));
        }
        if hdr.generation_id <= prev_gen {
            return Err(PackIoError::NonAscendingDeltaGeneration {
                prev: prev_gen,
                current: hdr.generation_id,
            });
        }
        prev_gen = hdr.generation_id;
        layers.push(PackGenLayer {
            gen_id: hdr.generation_id,
            num_docs: hdr.num_docs,
            pack_tombstones: view.section_slice(SectionKind::TombstoneBitset)?,
        });
    }

    let sidecar = match tombstones {
        Some(tb_buf) => Some(TombstoneFileView::parse(tb_buf.as_slice())?),
        None => None,
    };

    let overlay = OverlayTombstones::new(pack_id_hash, layers, sidecar)?;
    let stats = overlay.stats();
    let elapsed_micros = start.elapsed().as_micros();

    Ok(BundleVerifyReport {
        pack_id_hash,
        model_id_hash,
        base_docs,
        delta_count: deltas.len(),
        delta_docs: stats.delta_docs,
        deleted_docs: stats.deleted_docs,
        live_docs: stats.live_docs,
        compaction_needed: stats.compaction_needed,
        elapsed_micros,
    })
}

/// Verifies a standalone `.srk` file (either base or standalone delta).
pub fn verify_single_srk(path: &Path) -> Result<BundleVerifyReport, PackIoError> {
    let start = Instant::now();
    let mapped = MappedBuffer::open_readonly_cow(path)?;
    let view = SrkView::parse(mapped.as_slice())?;
    let hdr = view.header();
    let total = u64::from(hdr.num_docs);
    let deleted = count_bitset_deleted(view.section_slice(SectionKind::TombstoneBitset)?, total);
    let (base_docs, delta_count, delta_docs) = if hdr.flags.is_delta() {
        (0, 1, total)
    } else {
        (hdr.num_docs, 0, 0)
    };
    let live_docs = total.saturating_sub(deleted);
    let compaction_needed = total > 0 && u128::from(deleted) * 100 > u128::from(total) * 15;
    Ok(BundleVerifyReport {
        pack_id_hash: hdr.pack_id_hash,
        model_id_hash: hdr.model_id_hash,
        base_docs,
        delta_count,
        delta_docs,
        deleted_docs: deleted,
        live_docs,
        compaction_needed,
        elapsed_micros: start.elapsed().as_micros(),
    })
}

fn count_bitset_deleted(
    bitset: Option<seark_core::checked_slice::CheckedSlice<'_>>,
    num_docs: u64,
) -> u64 {
    let Some(slice) = bitset else {
        return 0;
    };
    let full_bytes = num_docs / 8;
    let rem_bits = num_docs % 8;
    let mut deleted = 0u64;
    for idx in 0..full_bytes {
        let b = slice.read_u8(idx).unwrap_or(0);
        deleted = deleted.saturating_add(u64::from(b.count_ones()));
    }
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        let b = slice.read_u8(full_bytes).unwrap_or(0);
        deleted = deleted.saturating_add(u64::from((b & mask).count_ones()));
    }
    deleted
}

#[cfg(test)]
mod tests {
    use super::*;
    use seark_core::hash::xxh3_64;
    use seark_core::srk_format::{DenseQuant, SrkFlags};
    use seark_core::srk_writer::{
        SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset,
    };
    use seark_core::tombstone::TombstoneFileBuilder;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("seark_io_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn active_rev_atomic_roundtrip_and_validation() {
        let dir = temp_dir("active_rev");
        let rec = ActiveRevRecord {
            rev: "rev-2026_12-001".to_owned(),
            base_blake3_hex: "a".repeat(64),
            catalog_epoch: 42,
        };
        write_active_rev_atomic(&dir, &rec).expect("write ACTIVE_REV");
        let loaded = read_active_rev(&dir).expect("read ACTIVE_REV");
        assert_eq!(loaded, rec);
        assert!(!dir.join(ACTIVE_REV_TMP_FILENAME).exists());

        let bad_rev = ActiveRevRecord {
            rev: "../escape".to_owned(),
            base_blake3_hex: "a".repeat(64),
            catalog_epoch: 1,
        };
        assert!(write_active_rev_atomic(&dir, &bad_rev).is_err());

        let bad_hash = ActiveRevRecord {
            rev: "ok".to_owned(),
            base_blake3_hex: "A".repeat(64),
            catalog_epoch: 1,
        };
        assert!(write_active_rev_atomic(&dir, &bad_hash).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verified_pack_bundle_base_delta_and_tombstones() {
        let dir = temp_dir("bundle");
        let pack_id = xxh3_64(b"test-pack");
        let model_id = xxh3_64(b"test-model");

        let base_bytes = SrkBuilder::build_pack(
            &SrkPackMeta {
                flags: SrkFlags::from_bits(SrkFlags::UNIT_NORM_DENSE).unwrap(),
                num_docs: 100,
                dense_dim: 64,
                dense_quant: DenseQuant::Binary1b,
                model_id_hash: model_id,
                generation_id: 0,
                pack_id_hash: pack_id,
            },
            vec![SrkSectionInput {
                kind: SectionKind::TombstoneBitset,
                flags: 0,
                elem_count: 100,
                payload: encode_tombstone_bitset(100, &[1]).unwrap(),
            }],
        )
        .expect("build base");
        let base_path = dir.join("base.srk");
        fs::write(&base_path, &base_bytes).expect("write base");

        let delta_bytes = SrkBuilder::build_pack(
            &SrkPackMeta {
                flags: SrkFlags::from_bits(SrkFlags::IS_DELTA | SrkFlags::UNIT_NORM_DENSE).unwrap(),
                num_docs: 10,
                dense_dim: 64,
                dense_quant: DenseQuant::Binary1b,
                model_id_hash: model_id,
                generation_id: 1,
                pack_id_hash: pack_id,
            },
            vec![SrkSectionInput {
                kind: SectionKind::TombstoneBitset,
                flags: 0,
                elem_count: 10,
                payload: encode_tombstone_bitset(10, &[]).unwrap(),
            }],
        )
        .expect("build delta");
        let delta_path = dir.join("delta-0001.srk");
        fs::write(&delta_path, &delta_bytes).expect("write delta");

        let mut tb = TombstoneFileBuilder::new(pack_id, 1);
        tb.add_generation(0, 100, &[1, 3]).expect("add gen 0");
        tb.add_generation(1, 10, &[2]).expect("add gen 1");
        let tb_path = dir.join("tombstones.bin");
        fs::write(&tb_path, tb.build().expect("build tb")).expect("write tb");

        let bundle = VerifiedPackBundle::open_and_verify(
            &base_path,
            std::slice::from_ref(&delta_path),
            Some(&tb_path),
        )
        .expect("verify bundle");
        let rep = bundle.report();
        assert_eq!(rep.pack_id_hash, pack_id);
        assert_eq!(rep.model_id_hash, model_id);
        assert_eq!(rep.base_docs, 100);
        assert_eq!(rep.delta_count, 1);
        assert_eq!(rep.delta_docs, 10);
        assert_eq!(rep.deleted_docs, 3);
        assert_eq!(rep.live_docs, 107);
        assert!(!rep.compaction_needed);

        let fast = VerifiedPackBundle::open_fast_mount(&base_path, &[delta_path], Some(&tb_path))
            .expect("fast mount");
        assert_eq!(fast.report().live_docs, 107);

        set_file_readonly(&base_path).expect("set readonly");
        // Restore write permission before temp cleanup for Windows portability.
        if let Ok(meta) = fs::metadata(&base_path) {
            let mut perms = meta.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            let _ = fs::set_permissions(&base_path, perms);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
