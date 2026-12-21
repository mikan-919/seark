// SPDX-License-Identifier: MIT OR Apache-2.0
//! 3-OS Atomic Live Git Worktree 3-Tier LSM Incremental Codebase Synchronizer
//! (`#![forbid(unsafe_code)]`, `std`-only).
//!
//! Maintains `<store_dir>/_workspaces/<ws-slug-hash>/` containing:
//! - `ACTIVE_REV` atomic pointer (`rev=ws-s<sync_seq>`)
//! - `revs/<rev>/base.srk` (`generation_id = 0`)
//! - `revs/<rev>/delta-NNNN.srk` (`generation_id >= 1`, `IS_DELTA`)
//! - `revs/<rev>/tombstones.bin` (exact complement of live `WorktreeFileEntry` spans)
//! - `revs/<rev>/manifest.swst` (`SRKWST\0\0` v1 BLAKE3 + CRC32C verified file index)

use core::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use seark_core::compaction::{CompactionOptions, compact_pack_mount};
use seark_core::hash::{blake3_hash, xxh3_64};
use seark_core::l1_engine::PackMount;
use seark_core::srk_format::{SrkVerifyError, SrkView};
use seark_core::tombstone::TombstoneFileView;
use seark_core::worktree_lsm::{
    DiskFileStat, SwstError, WORKTREE_DEFAULT_DENSE_DIM, WORKTREE_MAX_CHUNK_CHARS, WorktreeChunk,
    WorktreeFileEntry, WorktreeManifest, WorktreeSrkBuildOptions, build_worktree_srk_generation,
    chunk_source_file, classify_worktree_diff, is_indexable_source_path, is_safe_worktree_rel_path,
};

use crate::registry::{MountedStorePack, clear_readonly_tree, hex_encode_32, open_store_pack_fast};
use crate::{
    ActiveRevRecord, PackIoError, VerifiedPackBundle, read_active_rev, set_file_readonly,
    validate_rev_slug, write_active_rev_atomic,
};

/// Isolated subdirectory inside `<store_dir>` holding per-workspace Tier-1 live code packs
/// so `list_store_packs_fast(<store_dir>)` never leaks another repository's private code.
pub const WORKSPACES_STORE_SUBDIR: &str = "_workspaces";
/// Filename of the `.swst` v1 worktree state manifest inside each revision directory.
pub const WORKTREE_MANIFEST_FILENAME: &str = "manifest.swst";
/// Default single-file size ceiling for source indexing (`512 KiB`).
pub const DEFAULT_MAX_SOURCE_FILE_BYTES: u64 = 512 * 1024;
/// Default maximum source files indexed per workspace (`50,000`).
pub const DEFAULT_MAX_WORKTREE_FILES: usize = 50_000;
/// Number of recent revisions retained on disk during automatic old-revision GC.
const MAX_RETAINED_WORKTREE_REVS: usize = 2;

/// Returns `<store_dir>/_workspaces`.
#[must_use]
pub fn worktree_store_root(store_dir: &Path) -> PathBuf {
    store_dir.join(WORKSPACES_STORE_SUBDIR)
}

/// Computes a deterministic, collision-free `pack_id` slug (`ws-<slug>-<8hex>`) for `workspace_dir`.
#[must_use]
pub fn workspace_pack_id_for_dir(workspace_dir: &Path) -> String {
    let canon = fs::canonicalize(workspace_dir).unwrap_or_else(|_| workspace_dir.to_path_buf());
    let raw_name = canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace");
    let slug = sanitize_slug(raw_name, 24);
    let path_hash = xxh3_64(canon.to_string_lossy().as_bytes()) as u32;
    format!("ws-{slug}-{path_hash:08x}")
}

/// Derives the default `scope_tag` for a live workspace directory (e.g. `"seark"`).
#[must_use]
pub fn workspace_default_scope_tag(workspace_dir: &Path) -> String {
    let canon = fs::canonicalize(workspace_dir).unwrap_or_else(|_| workspace_dir.to_path_buf());
    let raw_name = canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace");
    sanitize_slug(raw_name, 32)
}

fn sanitize_slug(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    for b in raw.bytes() {
        if out.len() >= max_len {
            break;
        }
        if b.is_ascii_alphanumeric() {
            out.push((b as char).to_ascii_lowercase());
        } else if matches!(b, b'-' | b'_' | b'.') && !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "workspace".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Options controlling `sync_worktree_pack`.
#[derive(Clone, Debug)]
pub struct WorktreeSyncOptions {
    pub pack_id_override: Option<String>,
    pub scope_tag_override: Option<String>,
    pub dense_dim: u16,
    pub max_chunk_chars: usize,
    pub max_file_bytes: u64,
    pub max_files: usize,
    /// Re-verify `BLAKE3` content hashes even when `(mtime_secs, byte_len)` matches `.swst`.
    pub force_hash_check: bool,
    /// Discard existing generations and build a fresh `generation_id = 0` `base.srk`.
    pub force_rebuild: bool,
    /// Force lossless compaction into `generation_id = 0` even below the 15% threshold.
    pub force_compact: bool,
    /// Automatically compact when `OverlayTombstones` reports the 15% threshold (`true` by default).
    pub auto_compact: bool,
}

impl Default for WorktreeSyncOptions {
    fn default() -> Self {
        Self {
            pack_id_override: None,
            scope_tag_override: None,
            dense_dim: WORKTREE_DEFAULT_DENSE_DIM,
            max_chunk_chars: WORKTREE_MAX_CHUNK_CHARS,
            max_file_bytes: DEFAULT_MAX_SOURCE_FILE_BYTES,
            max_files: DEFAULT_MAX_WORKTREE_FILES,
            force_hash_check: false,
            force_rebuild: false,
            force_compact: false,
            auto_compact: true,
        }
    }
}

/// Telemetry returned by [`sync_worktree_pack`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeSyncReport {
    pub pack_id: String,
    pub scope_tag: String,
    pub workspace_dir: PathBuf,
    pub active_rev: String,
    pub sync_seq: u64,
    pub generation_id: u16,
    pub delta_count: usize,
    pub indexed_files: usize,
    pub fast_unchanged_files: usize,
    pub hash_unchanged_files: usize,
    pub updated_or_added_files: usize,
    pub deleted_files: usize,
    pub live_docs: u64,
    pub deleted_docs: u64,
    pub compacted: bool,
    pub was_noop: bool,
    pub elapsed_micros: u128,
}

/// Read-only status summary returned by [`inspect_worktree_pack_status`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreePackStatus {
    pub pack_id: String,
    pub workspace_dir: PathBuf,
    pub active_rev: String,
    pub sync_seq: u64,
    pub tracked_files: usize,
    pub base_docs: u32,
    pub delta_count: usize,
    pub delta_docs: u64,
    pub deleted_docs: u64,
    pub live_docs: u64,
    pub compaction_needed: bool,
}

/// Errors returned during worktree scanning, `.swst` verification, or incremental `.srk` staging.
#[derive(Debug)]
pub enum WorktreeSyncError {
    Io(io::Error),
    Swst(SwstError),
    Srk(SrkVerifyError),
    Pack(PackIoError),
    InvalidPackId(String),
    NoIndexableFiles(PathBuf),
    InternalInvariant(String),
}

impl fmt::Display for WorktreeSyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "worktree I/O error: {e}"),
            Self::Swst(e) => write!(f, "worktree manifest (.swst) error: {e}"),
            Self::Srk(e) => write!(f, "worktree SRK build error: {e}"),
            Self::Pack(e) => write!(f, "worktree pack verification error: {e}"),
            Self::InvalidPackId(id) => write!(f, "invalid worktree pack_id '{id}'"),
            Self::NoIndexableFiles(dir) => {
                write!(
                    f,
                    "no indexable UTF-8 source files found in '{}'",
                    dir.display()
                )
            }
            Self::InternalInvariant(msg) => write!(f, "worktree LSM invariant failure: {msg}"),
        }
    }
}

impl std::error::Error for WorktreeSyncError {}

impl From<io::Error> for WorktreeSyncError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<SwstError> for WorktreeSyncError {
    fn from(value: SwstError) -> Self {
        Self::Swst(value)
    }
}

impl From<SrkVerifyError> for WorktreeSyncError {
    fn from(value: SrkVerifyError) -> Self {
        Self::Srk(value)
    }
}

impl From<PackIoError> for WorktreeSyncError {
    fn from(value: PackIoError) -> Self {
        Self::Pack(value)
    }
}

/// Fast-mounts an already-synced Tier-1 worktree pack from `<store_dir>/_workspaces/<pack_id>`
/// in `< 1 ms` using zero-copy `VerifiedPackBundle::open_fast_mount`.
pub fn open_worktree_pack_fast(
    workspace_dir: &Path,
    store_dir: &Path,
    pack_id_override: Option<&str>,
) -> Result<MountedStorePack, WorktreeSyncError> {
    let pack_id = match pack_id_override.filter(|s| !s.trim().is_empty()) {
        Some(explicit) => explicit.trim().to_owned(),
        None => workspace_pack_id_for_dir(workspace_dir),
    };
    let ws_root = worktree_store_root(store_dir);
    open_store_pack_fast(&ws_root, &pack_id)
        .map_err(|e| WorktreeSyncError::InternalInvariant(e.to_string()))
}

/// Inspects the current on-disk Tier-1 worktree pack status (`ACTIVE_REV` + `manifest.swst` + bundle stats),
/// returning `Ok(None)` if `workspace_dir` has not yet been indexed.
pub fn inspect_worktree_pack_status(
    workspace_dir: &Path,
    store_dir: &Path,
    pack_id_override: Option<&str>,
) -> Result<Option<WorktreePackStatus>, WorktreeSyncError> {
    let canon = fs::canonicalize(workspace_dir).unwrap_or_else(|_| workspace_dir.to_path_buf());
    let pack_id = match pack_id_override.filter(|s| !s.trim().is_empty()) {
        Some(explicit) => explicit.trim().to_owned(),
        None => workspace_pack_id_for_dir(&canon),
    };
    let ws_root = worktree_store_root(store_dir);
    let pack_root = ws_root.join(&pack_id);
    if !pack_root.join(crate::ACTIVE_REV_FILENAME).is_file() {
        return Ok(None);
    }

    let mounted = open_store_pack_fast(&ws_root, &pack_id)
        .map_err(|e| WorktreeSyncError::InternalInvariant(e.to_string()))?;
    let rev_dir = pack_root.join("revs").join(&mounted.active_rev.rev);
    let swst_bytes = fs::read(rev_dir.join(WORKTREE_MANIFEST_FILENAME))?;
    let manifest = WorktreeManifest::from_swst_bytes(&swst_bytes)?;
    let rep = mounted.bundle.report();

    Ok(Some(WorktreePackStatus {
        pack_id,
        workspace_dir: canon,
        active_rev: mounted.active_rev.rev,
        sync_seq: manifest.sync_seq,
        tracked_files: manifest.files.len(),
        base_docs: rep.base_docs,
        delta_count: rep.delta_count,
        delta_docs: rep.delta_docs,
        deleted_docs: rep.deleted_docs,
        live_docs: rep.live_docs,
        compaction_needed: rep.compaction_needed,
    }))
}

/// Synchronizes `workspace_dir` into its Tier-1 3-generation LSM `.srk` pack inside
/// `<store_dir>/_workspaces/<pack_id>`:
/// - Skips unchanged files in O(N) `stat` calls when `(mtime_secs, byte_len)` matches `manifest.swst`.
/// - Emits incremental `delta-NNNN.srk` + complement `tombstones.bin` when files are edited/added/deleted.
/// - Automatically runs lossless 15% compaction + `remap_after_compaction` without re-reading unchanged source files.
pub fn sync_worktree_pack(
    workspace_dir: &Path,
    store_dir: &Path,
    opts: &WorktreeSyncOptions,
) -> Result<WorktreeSyncReport, WorktreeSyncError> {
    let start = Instant::now();
    let canon_dir = fs::canonicalize(workspace_dir)?;
    let pack_id = match opts
        .pack_id_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(p) => p.to_owned(),
        None => workspace_pack_id_for_dir(&canon_dir),
    };
    validate_rev_slug(&pack_id).map_err(|_| WorktreeSyncError::InvalidPackId(pack_id.clone()))?;

    let scope_tag = match opts
        .scope_tag_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(s) => s.to_owned(),
        None => workspace_default_scope_tag(&canon_dir),
    };

    let pack_id_hash = xxh3_64(pack_id.as_bytes());
    let ws_root = worktree_store_root(store_dir);
    let pack_root = ws_root.join(&pack_id);
    let revs_dir = pack_root.join("revs");
    fs::create_dir_all(&revs_dir)?;

    let scanned = scan_worktree_stats(&canon_dir, opts.max_file_bytes, opts.max_files)?;
    if scanned.is_empty() {
        return Err(WorktreeSyncError::NoIndexableFiles(canon_dir));
    }
    let today_days = current_epoch_days();

    // Attempt incremental sync if an active revision + valid `manifest.swst` exist.
    let prev_state = if opts.force_rebuild {
        None
    } else {
        load_previous_worktree_state(&pack_root, pack_id_hash)
    };

    if let Some((prev_active, prev_rev_dir, prev_manifest)) = prev_state {
        let diff = classify_worktree_diff(&prev_manifest, &scanned, opts.force_hash_check);

        let mut next_manifest = prev_manifest.clone();
        let mut hash_unchanged_files = 0usize;
        let mut changed_files: Vec<(DiskFileStat, [u8; 32], Vec<WorktreeChunk>)> = Vec::new();
        let mut extra_deleted_count = 0usize;

        for path in &diff.deleted_paths {
            next_manifest.files.remove(path);
        }

        for cand in diff.candidates_to_read {
            let full_path = canon_dir.join(&cand.rel_path);
            let Ok(raw_bytes) = fs::read(&full_path) else {
                if next_manifest.files.remove(&cand.rel_path).is_some() {
                    extra_deleted_count += 1;
                }
                continue;
            };
            if raw_bytes.contains(&0) {
                if next_manifest.files.remove(&cand.rel_path).is_some() {
                    extra_deleted_count += 1;
                }
                continue;
            }
            let Ok(text) = std::str::from_utf8(&raw_bytes) else {
                if next_manifest.files.remove(&cand.rel_path).is_some() {
                    extra_deleted_count += 1;
                }
                continue;
            };

            let b3 = blake3_hash(&raw_bytes);
            if let Some(existing) = next_manifest.files.get_mut(&cand.rel_path)
                && existing.blake3 == b3
            {
                existing.mtime_secs = cand.mtime_secs;
                existing.byte_len = cand.byte_len;
                hash_unchanged_files += 1;
                continue;
            }

            let chunks = chunk_source_file(
                &cand.rel_path,
                text,
                &scope_tag,
                today_days,
                opts.max_chunk_chars,
            );
            if chunks.is_empty() {
                if next_manifest.files.remove(&cand.rel_path).is_some() {
                    extra_deleted_count += 1;
                }
                continue;
            }
            changed_files.push((cand, b3, chunks));
        }

        let total_deleted_files = diff.deleted_paths.len() + extra_deleted_count;

        // Ultra-fast No-Op path (< 2 ms): zero files added, modified, or deleted (and no uncompacted deltas when force_compact is requested)!
        let has_uncompacted_state =
            next_manifest.generations.len() > 1 || next_manifest.total_deleted_docs() > 0;
        if changed_files.is_empty()
            && total_deleted_files == 0
            && !(opts.force_compact && has_uncompacted_state)
        {
            let delta_count = next_manifest.generations.len().saturating_sub(1);
            return Ok(WorktreeSyncReport {
                pack_id,
                scope_tag,
                workspace_dir: canon_dir,
                active_rev: prev_active.rev,
                sync_seq: prev_manifest.sync_seq,
                generation_id: prev_manifest.max_generation_id(),
                delta_count,
                indexed_files: next_manifest.files.len(),
                fast_unchanged_files: diff.fast_unchanged,
                hash_unchanged_files,
                updated_or_added_files: 0,
                deleted_files: 0,
                live_docs: next_manifest.total_live_docs(),
                deleted_docs: next_manifest.total_deleted_docs(),
                compacted: false,
                was_noop: true,
                elapsed_micros: start.elapsed().as_micros(),
            });
        }

        if next_manifest.files.is_empty() && changed_files.is_empty() {
            return Err(WorktreeSyncError::NoIndexableFiles(canon_dir));
        }

        next_manifest.sync_seq = prev_manifest.sync_seq.saturating_add(1);
        let new_rev = format!("ws-s{}", next_manifest.sync_seq);
        let staging_dir = revs_dir.join(format!("{new_rev}.staging_{}", std::process::id()));
        reset_dir(&staging_dir)?;

        // Link existing `base.srk` and `delta-*.srk` files into staging.
        let prev_base = prev_rev_dir.join("base.srk");
        let staged_base = staging_dir.join("base.srk");
        link_or_copy(&prev_base, &staged_base)?;

        let prev_deltas = collect_sorted_delta_paths(&prev_rev_dir)?;
        let mut staged_deltas = Vec::with_capacity(prev_deltas.len() + 1);
        for dp in &prev_deltas {
            let fname = dp.file_name().ok_or_else(|| {
                WorktreeSyncError::InternalInvariant("missing delta filename".to_owned())
            })?;
            let dst = staging_dir.join(fname);
            link_or_copy(dp, &dst)?;
            staged_deltas.push(dst);
        }

        let mut active_gen = next_manifest.max_generation_id();
        let updated_or_added_files = changed_files.len();

        if !changed_files.is_empty() {
            let next_gen = active_gen.checked_add(1).ok_or_else(|| {
                WorktreeSyncError::InternalInvariant(
                    "worktree delta generation overflow; run compaction".to_owned(),
                )
            })?;
            let mut delta_chunks: Vec<WorktreeChunk> = Vec::new();
            for (stat, b3, file_chunks) in changed_files {
                let doc_start = delta_chunks.len() as u32;
                let doc_count = file_chunks.len() as u32;
                delta_chunks.extend(file_chunks);
                next_manifest.files.insert(
                    stat.rel_path.clone(),
                    WorktreeFileEntry {
                        rel_path: stat.rel_path,
                        mtime_secs: stat.mtime_secs,
                        byte_len: stat.byte_len,
                        blake3: b3,
                        gen_id: next_gen,
                        doc_start,
                        doc_count,
                    },
                );
            }
            next_manifest
                .generations
                .insert(next_gen, delta_chunks.len() as u32);
            let delta_bytes = build_worktree_srk_generation(
                &delta_chunks,
                &WorktreeSrkBuildOptions {
                    pack_id_hash,
                    generation_id: next_gen,
                    dense_dim: opts.dense_dim,
                    ..WorktreeSrkBuildOptions::default()
                },
            )?;
            let delta_path = staging_dir.join(format!("delta-{next_gen:04}.srk"));
            fs::write(&delta_path, &delta_bytes)?;
            staged_deltas.push(delta_path);
            active_gen = next_gen;
        }

        let staged_tb_opt = if next_manifest.total_deleted_docs() > 0 || !staged_deltas.is_empty() {
            next_manifest.tombstone_seq = prev_manifest.tombstone_seq.saturating_add(1);
            let tb_bytes =
                next_manifest.build_complement_tombstones_bytes(next_manifest.tombstone_seq)?;
            let tb_path = staging_dir.join("tombstones.bin");
            fs::write(&tb_path, &tb_bytes)?;
            Some(tb_path)
        } else {
            None
        };

        let verified = VerifiedPackBundle::open_and_verify(
            &staged_base,
            &staged_deltas,
            staged_tb_opt.as_deref(),
        )?;
        let should_compact = (opts.auto_compact && verified.report().compaction_needed)
            || (opts.force_compact
                && (verified.report().delta_count > 0 || verified.report().deleted_docs > 0));

        let mut final_base_b3 = prev_active.base_blake3_hex;
        let mut compacted = false;
        let mut final_live_docs = verified.report().live_docs;
        let mut final_deleted_docs = verified.report().deleted_docs;
        let mut final_delta_count = verified.report().delta_count;

        if should_compact {
            let bv = SrkView::parse_structural(verified.base_bytes())?;
            let mut dvs = Vec::with_capacity(verified.deltas().len());
            for d in verified.deltas() {
                dvs.push(SrkView::parse_structural(d.as_slice())?);
            }
            let tv = match verified.tombstone_bytes() {
                Some(tb) => Some(TombstoneFileView::parse(tb).map_err(PackIoError::Tombstone)?),
                None => None,
            };
            let mount = PackMount::new(bv, dvs, tv)
                .map_err(|e| WorktreeSyncError::InternalInvariant(e.to_string()))?;
            let comp = compact_pack_mount(
                &mount,
                &CompactionOptions {
                    dedup_latest_url_anchor: false,
                },
            )
            .map_err(|e| WorktreeSyncError::InternalInvariant(e.to_string()))?;

            let remapped_docs = next_manifest.remap_after_compaction()?;
            if remapped_docs != comp.stats.new_base_docs {
                return Err(WorktreeSyncError::InternalInvariant(format!(
                    "P9a compaction remap mismatch: manifest={} vs srk={}",
                    remapped_docs, comp.stats.new_base_docs
                )));
            }

            drop(verified);
            for dp in &staged_deltas {
                let _ = fs::remove_file(dp);
            }
            staged_deltas.clear();
            if let Some(ref tp) = staged_tb_opt {
                let _ = fs::remove_file(tp);
            }
            // IMPORTANT: unlink hard-linked `staged_base` BEFORE writing compacted bytes so
            // `prev_rev_dir/base.srk` is never mutated in place!
            let _ = fs::remove_file(&staged_base);
            fs::write(&staged_base, &comp.srk_bytes)?;

            let recheck = VerifiedPackBundle::open_and_verify(&staged_base, &[], None)?;
            final_live_docs = recheck.report().live_docs;
            final_deleted_docs = 0;
            final_delta_count = 0;
            active_gen = 0;
            final_base_b3 = hex_encode_32(&blake3_hash(&comp.srk_bytes));
            compacted = true;
        } else {
            drop(verified);
        }

        let swst_bytes = next_manifest.to_swst_bytes()?;
        let staged_swst = staging_dir.join(WORKTREE_MANIFEST_FILENAME);
        fs::write(&staged_swst, &swst_bytes)?;

        let _ = set_file_readonly(&staged_base);
        for dp in &staged_deltas {
            let _ = set_file_readonly(dp);
        }
        if !compacted && let Some(ref tp) = staged_tb_opt {
            let _ = set_file_readonly(tp);
        }
        let _ = set_file_readonly(&staged_swst);

        let final_rev_dir = revs_dir.join(&new_rev);
        if final_rev_dir.exists() {
            clear_readonly_tree(&final_rev_dir);
            fs::remove_dir_all(&final_rev_dir)?;
        }
        fs::rename(&staging_dir, &final_rev_dir)?;

        write_active_rev_atomic(
            &pack_root,
            &ActiveRevRecord {
                rev: new_rev.clone(),
                base_blake3_hex: final_base_b3,
                catalog_epoch: next_manifest.sync_seq,
            },
        )?;
        gc_old_worktree_revs(&revs_dir, &new_rev);

        return Ok(WorktreeSyncReport {
            pack_id,
            scope_tag,
            workspace_dir: canon_dir,
            active_rev: new_rev,
            sync_seq: next_manifest.sync_seq,
            generation_id: active_gen,
            delta_count: final_delta_count,
            indexed_files: next_manifest.files.len(),
            fast_unchanged_files: diff.fast_unchanged,
            hash_unchanged_files,
            updated_or_added_files,
            deleted_files: total_deleted_files,
            live_docs: final_live_docs,
            deleted_docs: final_deleted_docs,
            compacted,
            was_noop: false,
            elapsed_micros: start.elapsed().as_micros(),
        });
    }

    // Cold full build (`generation_id = 0` `base.srk` + `manifest.swst`).
    let mut all_chunks: Vec<WorktreeChunk> = Vec::new();
    let mut manifest = WorktreeManifest::new(pack_id_hash);
    manifest.sync_seq = 1;

    for st in scanned {
        let full_path = canon_dir.join(&st.rel_path);
        let Ok(raw_bytes) = fs::read(&full_path) else {
            continue;
        };
        if raw_bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&raw_bytes) else {
            continue;
        };
        let file_chunks = chunk_source_file(
            &st.rel_path,
            text,
            &scope_tag,
            today_days,
            opts.max_chunk_chars,
        );
        if file_chunks.is_empty() {
            continue;
        }
        let doc_start = all_chunks.len() as u32;
        let doc_count = file_chunks.len() as u32;
        let b3 = blake3_hash(&raw_bytes);
        all_chunks.extend(file_chunks);
        manifest.files.insert(
            st.rel_path.clone(),
            WorktreeFileEntry {
                rel_path: st.rel_path,
                mtime_secs: st.mtime_secs,
                byte_len: st.byte_len,
                blake3: b3,
                gen_id: 0,
                doc_start,
                doc_count,
            },
        );
    }

    if all_chunks.is_empty() {
        return Err(WorktreeSyncError::NoIndexableFiles(canon_dir));
    }

    manifest.generations.insert(0, all_chunks.len() as u32);
    let base_bytes = build_worktree_srk_generation(
        &all_chunks,
        &WorktreeSrkBuildOptions {
            pack_id_hash,
            generation_id: 0,
            dense_dim: opts.dense_dim,
            ..WorktreeSrkBuildOptions::default()
        },
    )?;

    let new_rev = String::from("ws-s1");
    let staging_dir = revs_dir.join(format!("{new_rev}.staging_{}", std::process::id()));
    reset_dir(&staging_dir)?;

    let staged_base = staging_dir.join("base.srk");
    fs::write(&staged_base, &base_bytes)?;
    let verified = VerifiedPackBundle::open_and_verify(&staged_base, &[], None)?;
    let live_docs = verified.report().live_docs;
    drop(verified);

    let swst_bytes = manifest.to_swst_bytes()?;
    let staged_swst = staging_dir.join(WORKTREE_MANIFEST_FILENAME);
    fs::write(&staged_swst, &swst_bytes)?;

    let _ = set_file_readonly(&staged_base);
    let _ = set_file_readonly(&staged_swst);

    let final_rev_dir = revs_dir.join(&new_rev);
    if final_rev_dir.exists() {
        clear_readonly_tree(&final_rev_dir);
        fs::remove_dir_all(&final_rev_dir)?;
    }
    fs::rename(&staging_dir, &final_rev_dir)?;

    let base_b3 = hex_encode_32(&blake3_hash(&base_bytes));
    write_active_rev_atomic(
        &pack_root,
        &ActiveRevRecord {
            rev: new_rev.clone(),
            base_blake3_hex: base_b3,
            catalog_epoch: 1,
        },
    )?;
    gc_old_worktree_revs(&revs_dir, &new_rev);

    let indexed_files = manifest.files.len();
    Ok(WorktreeSyncReport {
        pack_id,
        scope_tag,
        workspace_dir: canon_dir,
        active_rev: new_rev,
        sync_seq: 1,
        generation_id: 0,
        delta_count: 0,
        indexed_files,
        fast_unchanged_files: 0,
        hash_unchanged_files: 0,
        updated_or_added_files: indexed_files,
        deleted_files: 0,
        live_docs,
        deleted_docs: 0,
        compacted: false,
        was_noop: false,
        elapsed_micros: start.elapsed().as_micros(),
    })
}

fn load_previous_worktree_state(
    pack_root: &Path,
    expected_pack_id_hash: u64,
) -> Option<(ActiveRevRecord, PathBuf, WorktreeManifest)> {
    let active = read_active_rev(pack_root).ok()?;
    let rev_dir = pack_root.join("revs").join(&active.rev);
    if !rev_dir.join("base.srk").is_file() {
        return None;
    }
    let swst_raw = fs::read(rev_dir.join(WORKTREE_MANIFEST_FILENAME)).ok()?;
    let manifest = WorktreeManifest::from_swst_bytes(&swst_raw).ok()?;
    if manifest.pack_id_hash != expected_pack_id_hash {
        return None;
    }
    Some((active, rev_dir, manifest))
}

fn reset_dir(dir: &Path) -> io::Result<()> {
    if dir.exists() {
        clear_readonly_tree(dir);
        fs::remove_dir_all(dir)?;
    }
    fs::create_dir_all(dir)
}

fn link_or_copy(src: &Path, dst: &Path) -> io::Result<()> {
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst)?;
    }
    Ok(())
}

fn collect_sorted_delta_paths(rev_dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut deltas: Vec<(u16, PathBuf)> = Vec::new();
    for entry in fs::read_dir(rev_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(s) = fname.to_str() else {
            continue;
        };
        if let Some(mid) = s
            .strip_prefix("delta-")
            .and_then(|r| r.strip_suffix(".srk"))
            && let Ok(g) = mid.parse::<u16>()
            && g > 0
        {
            deltas.push((g, entry.path()));
        }
    }
    deltas.sort_by_key(|(g, _)| *g);
    Ok(deltas.into_iter().map(|(_, p)| p).collect())
}

fn gc_old_worktree_revs(revs_dir: &Path, active_rev: &str) {
    let Ok(entries) = fs::read_dir(revs_dir) else {
        return;
    };
    let mut numbered: Vec<(u64, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        if name.contains(".staging_") {
            continue;
        }
        if let Some(seq_str) = name.strip_prefix("ws-s")
            && let Ok(seq) = seq_str.parse::<u64>()
        {
            numbered.push((seq, name, p));
        }
    }
    numbered.sort_by_key(|(seq, _, _)| *seq);
    if numbered.len() <= MAX_RETAINED_WORKTREE_REVS {
        return;
    }
    let keep_from = numbered.len() - MAX_RETAINED_WORKTREE_REVS;
    for (_, name, dir_path) in &numbered[..keep_from] {
        if name != active_rev {
            clear_readonly_tree(dir_path);
            let _ = fs::remove_dir_all(dir_path);
        }
    }
}

fn current_epoch_days() -> u16 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    u16::try_from(secs / 86_400).unwrap_or(u16::MAX)
}

// ============================================================================
// Recursive `.gitignore`-Aware Worktree Stat Scanner (`std`-only)
// ============================================================================

#[derive(Clone, Debug)]
struct IgnoreRule {
    base_rel: String,
    pattern: String,
    dir_only: bool,
    anchored: bool,
}

impl IgnoreRule {
    fn matches(&self, rel_path: &str, is_dir: bool) -> bool {
        if self.dir_only && !is_dir {
            return false;
        }
        let scoped = if self.base_rel.is_empty() {
            rel_path
        } else if let Some(rest) = rel_path.strip_prefix(&self.base_rel) {
            let Some(stripped) = rest.strip_prefix('/') else {
                return false;
            };
            stripped
        } else {
            return false;
        };

        if self.anchored || self.pattern.contains('/') {
            wildcard_match(&self.pattern, scoped)
        } else {
            let basename = scoped.rsplit('/').next().unwrap_or(scoped);
            wildcard_match(&self.pattern, basename)
        }
    }
}

fn wildcard_match(pat: &str, text: &str) -> bool {
    if pat == "*" {
        return true;
    }
    if !pat.contains('*') && !pat.contains('?') {
        return pat == text;
    }
    let p = pat.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);

    while ti < t.len() {
        if pi < p.len() && (p[pi] == t[ti] || p[pi] == b'?') {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn load_gitignore_rules(dir: &Path, base_rel: &str, out: &mut Vec<IgnoreRule>) {
    let gi_path = dir.join(".gitignore");
    let Ok(raw) = fs::read_to_string(gi_path) else {
        return;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('!') {
            continue;
        }
        let mut pat = trimmed;
        let mut anchored = false;
        if let Some(stripped) = pat.strip_prefix('/') {
            pat = stripped;
            anchored = true;
        }
        let mut dir_only = false;
        if let Some(stripped) = pat.strip_suffix('/') {
            pat = stripped;
            dir_only = true;
        }
        if let Some(stripped) = pat.strip_prefix("**/") {
            pat = stripped;
        }
        if !pat.is_empty() {
            out.push(IgnoreRule {
                base_rel: base_rel.to_owned(),
                pattern: pat.to_owned(),
                dir_only,
                anchored,
            });
        }
    }
}

fn is_hardcoded_skipped_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target"
                | "node_modules"
                | "dist"
                | "build"
                | "out"
                | "__pycache__"
                | "venv"
                | "coverage"
                | "vendor"
                | "_workspaces"
        )
}

fn scan_worktree_stats(
    root: &Path,
    max_file_bytes: u64,
    max_files: usize,
) -> io::Result<Vec<DiskFileStat>> {
    let mut stats = Vec::new();
    let mut rules = Vec::new();
    walk_worktree_dir(root, "", max_file_bytes, max_files, &mut rules, &mut stats)?;
    stats.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(stats)
}

fn walk_worktree_dir(
    dir: &Path,
    rel_prefix: &str,
    max_file_bytes: u64,
    max_files: usize,
    rules: &mut Vec<IgnoreRule>,
    out: &mut Vec<DiskFileStat>,
) -> io::Result<()> {
    if out.len() >= max_files {
        return Ok(());
    }
    let saved_rule_len = rules.len();
    load_gitignore_rules(dir, rel_prefix, rules);

    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)?.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        if out.len() >= max_files {
            break;
        }
        let fname_os = entry.file_name();
        let Some(fname) = fname_os.to_str() else {
            continue;
        };
        let Ok(meta) = fs::symlink_metadata(entry.path()) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            continue;
        }

        let rel_path = if rel_prefix.is_empty() {
            fname.to_owned()
        } else {
            format!("{rel_prefix}/{fname}")
        };

        if ft.is_dir() {
            if is_hardcoded_skipped_dir(fname) {
                continue;
            }
            if rules.iter().any(|r| r.matches(&rel_path, true)) {
                continue;
            }
            walk_worktree_dir(
                &entry.path(),
                &rel_path,
                max_file_bytes,
                max_files,
                rules,
                out,
            )?;
        } else if ft.is_file() {
            if fname.starts_with('.') {
                continue;
            }
            let byte_len = meta.len();
            if byte_len == 0 || byte_len > max_file_bytes {
                continue;
            }
            if !is_safe_worktree_rel_path(&rel_path) || !is_indexable_source_path(&rel_path) {
                continue;
            }
            if rules.iter().any(|r| r.matches(&rel_path, false)) {
                continue;
            }
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            out.push(DiskFileStat {
                rel_path,
                mtime_secs,
                byte_len,
            });
        }
    }

    rules.truncate(saved_rule_len);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::list_store_packs_fast;
    use seark_core::l1_engine::{SearchKernels, SearchParams, search_packs_with_kernels};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "seark_ws_sync_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn query_mounted_worktree(
        ws_dir: &Path,
        store_dir: &Path,
        query: &str,
    ) -> Vec<(String, String)> {
        let mounted = open_worktree_pack_fast(ws_dir, store_dir, None).unwrap();
        let b = &mounted.bundle;
        let bv = SrkView::parse_structural(b.base_bytes()).unwrap();
        let dvs: Vec<SrkView<'_>> = b
            .deltas()
            .iter()
            .map(|d| SrkView::parse_structural(d.as_slice()).unwrap())
            .collect();
        let tv = b
            .tombstone_bytes()
            .map(|tb| TombstoneFileView::parse(tb).unwrap());
        let pm = PackMount::new(bv, dvs, tv).unwrap();
        let resp = search_packs_with_kernels(
            &[pm],
            &SearchParams {
                query: query.to_owned(),
                top_k: 5,
                max_per_url: 5,
                now_epoch_days: current_epoch_days(),
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        resp.hits
            .into_iter()
            .map(|h| (h.meta.title, h.meta.url))
            .collect()
    }

    #[test]
    fn live_worktree_lsm_cold_noop_delta_delete_autocompact_and_store_isolation() {
        let root = temp_dir("lifecycle");
        let ws = root.join("demo-repo");
        let store = root.join("store");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("ignored_gen")).unwrap();

        fs::write(ws.join(".gitignore"), "ignored_gen/\n*.tmp.rs\n").unwrap();
        fs::write(
            ws.join("ignored_gen/secret.rs"),
            "pub fn hidden_ignored_secret_fn() {}\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/alpha.rs"),
            "pub fn alpha_primary_router(x: usize) -> usize { x + 1 }\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/beta.rs"),
            "pub fn beta_legacy_dispatcher(y: usize) -> usize { y * 2 }\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/gamma.rs"),
            "\
pub fn gamma_first_stage() -> u32 { 1 }
pub fn gamma_second_stage() -> u32 { 2 }
pub fn gamma_third_stage() -> u32 { 3 }
pub fn gamma_fourth_stage() -> u32 { 4 }
pub fn gamma_fifth_stage() -> u32 { 5 }
pub fn gamma_sixth_stage() -> u32 { 6 }
",
        )
        .unwrap();

        let opts_no_auto = WorktreeSyncOptions {
            dense_dim: 64,
            auto_compact: false,
            ..WorktreeSyncOptions::default()
        };

        // 1. Cold initial index (`gen = 0`): indexes alpha, beta, gamma; skips `.gitignore`!
        let r1 = sync_worktree_pack(&ws, &store, &opts_no_auto).unwrap();
        assert!(!r1.was_noop);
        assert_eq!(r1.generation_id, 0);
        assert_eq!(r1.indexed_files, 3);
        assert_eq!(r1.live_docs, 8);
        assert_eq!(r1.deleted_docs, 0);

        // Verify `_workspaces` isolation: `list_store_packs_fast(&store)` MUST remain empty!
        assert!(list_store_packs_fast(&store).unwrap().is_empty());

        // Ignored file must never be indexed.
        let ign_hits = query_mounted_worktree(&ws, &store, "hidden_ignored_secret_fn");
        assert!(
            ign_hits
                .iter()
                .all(|(t, _)| !t.contains("hidden_ignored_secret_fn"))
        );

        // 2. Immediate re-sync with zero changes -> `was_noop == true`, `fast_unchanged_files == 3`!
        let r2 = sync_worktree_pack(&ws, &store, &opts_no_auto).unwrap();
        assert!(r2.was_noop);
        assert_eq!(r2.fast_unchanged_files, 3);
        assert_eq!(r2.sync_seq, 1);

        // 3. Edit `src/beta.rs` (changing size so mtime/len changes even within same second) + add `src/delta_new.py`:
        fs::write(
            ws.join("src/beta.rs"),
            "pub fn beta_modern_stream_handler(payload: &str) -> usize { payload.len() + 99 }\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/delta_new.py"),
            "def validate_katakana_worktree_bridge(token: str) -> bool:\n    return len(token) > 0\n",
        )
        .unwrap();

        let r3 = sync_worktree_pack(&ws, &store, &opts_no_auto).unwrap();
        assert!(!r3.was_noop);
        assert_eq!(r3.generation_id, 1);
        assert_eq!(r3.delta_count, 1);
        assert_eq!(r3.updated_or_added_files, 2);
        assert_eq!(r3.indexed_files, 4);
        assert_eq!(r3.live_docs, 9);
        assert_eq!(r3.deleted_docs, 1);

        // Old `beta_legacy_dispatcher` is tombstoned; new Katakana query hits `validate_katakana_worktree_bridge`!
        let old_beta = query_mounted_worktree(&ws, &store, "beta_legacy_dispatcher");
        assert!(
            old_beta
                .iter()
                .all(|(t, _)| !t.contains("beta_legacy_dispatcher"))
        );
        let ja_py = query_mounted_worktree(&ws, &store, "バリデートカタカナワークツリーブリッジ");
        assert!(!ja_py.is_empty());
        assert!(ja_py[0].0.contains("validate_katakana_worktree_bridge"));

        // 4. Delete `src/gamma.rs` (6 chunks deleted -> deleted > 15%) with `auto_compact: true`!
        fs::remove_file(ws.join("src/gamma.rs")).unwrap();
        let r4 = sync_worktree_pack(
            &ws,
            &store,
            &WorktreeSyncOptions {
                dense_dim: 64,
                auto_compact: true,
                ..WorktreeSyncOptions::default()
            },
        )
        .unwrap();
        assert!(r4.compacted);
        assert_eq!(r4.generation_id, 0);
        assert_eq!(r4.delta_count, 0);
        assert_eq!(r4.deleted_files, 1);
        assert_eq!(r4.indexed_files, 3);
        assert_eq!(r4.live_docs, 3);
        assert_eq!(r4.deleted_docs, 0);

        // 5. Post-compaction incremental delete of `src/delta_new.py` proves `remap_after_compaction`
        //    mapped `gen_id = 0` `doc_start` offsets 1-to-1 with `compact_pack_mount`!
        fs::remove_file(ws.join("src/delta_new.py")).unwrap();
        let r5 = sync_worktree_pack(&ws, &store, &opts_no_auto).unwrap();
        assert_eq!(r5.indexed_files, 2);
        assert_eq!(r5.live_docs, 2);
        let post_del_py = query_mounted_worktree(&ws, &store, "validate_katakana_worktree_bridge");
        assert!(post_del_py.iter().all(|(_, u)| !u.contains("delta_new.py")));
        let alpha_alive = query_mounted_worktree(&ws, &store, "アルファプライマリルーター");
        assert!(!alpha_alive.is_empty());
        assert!(alpha_alive[0].0.contains("alpha_primary_router"));

        let st = inspect_worktree_pack_status(&ws, &store, None)
            .unwrap()
            .unwrap();
        assert_eq!(st.tracked_files, 2);
        assert_eq!(st.live_docs, 2);

        clear_readonly_tree(&root);
        let _ = fs::remove_dir_all(&root);
    }
}
