// SPDX-License-Identifier: MIT OR Apache-2.0
//! Atomic 3-OS persistence for Autonomous L0 Working Memory (`.smem` v1) and lossless
//! promotion into standalone `.srk` files or active local store bundles (`delta-NNNN.srk` +
//! automatic `(url, anchor)` `tombstones.bin` upsert + `ACTIVE_REV` switch).

use core::fmt;
use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use seark_core::compaction::{CompactionOptions, build_upsert_tombstones, compact_pack_mount};
use seark_core::hash::{blake3_hash, xxh3_64};
use seark_core::l0_memory::{L0MemoryStore, MemoryPromoteOptions, SmemError};
use seark_core::l1_engine::PackMount;
use seark_core::srk_format::SrkView;
use seark_core::tombstone::TombstoneFileView;

use crate::registry::{clear_readonly_tree, default_store_dir};
use crate::{
    ActiveRevRecord, PackIoError, VerifiedPackBundle, read_active_rev, set_file_readonly,
    validate_rev_slug, write_active_rev_atomic,
};

/// Returns the current UNIX timestamp in seconds.
#[must_use]
pub fn current_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Errors occurring during `.smem` disk persistence or L0 -> L1 `.srk` store promotion.
#[derive(Debug)]
pub enum MemoryIoError {
    Io(io::Error),
    Smem(SmemError),
    Pack(PackIoError),
    InvalidPackId(String),
    StorePromotion(String),
}

impl From<io::Error> for MemoryIoError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<SmemError> for MemoryIoError {
    fn from(value: SmemError) -> Self {
        Self::Smem(value)
    }
}

impl From<PackIoError> for MemoryIoError {
    fn from(value: PackIoError) -> Self {
        Self::Pack(value)
    }
}

impl fmt::Display for MemoryIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "L0 memory I/O error: {e}"),
            Self::Smem(e) => write!(f, "{e}"),
            Self::Pack(e) => write!(f, "pack verification error during promotion: {e}"),
            Self::InvalidPackId(s) => write!(f, "invalid target pack_id '{s}'"),
            Self::StorePromotion(msg) => write!(f, "L0 -> L1 store promotion failed: {msg}"),
        }
    }
}

impl std::error::Error for MemoryIoError {}

/// Resolves the active `.smem` file path (`explicit` > `SEARK_MEMORY_PATH` >
/// workspace `.seark/memory.smem` if `.seark` or `.seark.toml` exists > OS user data dir).
#[must_use]
pub fn resolve_default_memory_path(
    explicit: Option<&Path>,
    workspace_root: Option<&Path>,
) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_path) = env::var("SEARK_MEMORY_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Some(ws) = workspace_root
        && (ws.join(".seark").is_dir()
            || ws.join(".seark/memory.smem").is_file()
            || ws.join(".seark.toml").is_file())
    {
        return ws.join(".seark").join("memory.smem");
    }
    let store_parent = default_store_dir()
        .parent()
        .map_or_else(default_store_dir, Path::to_path_buf);
    store_parent.join("memory").join("default.smem")
}

/// Loads and cryptographically verifies an existing `.smem` file, or initializes a fresh
/// [`L0MemoryStore`] if `path` does not yet exist on disk.
pub fn load_or_init_memory_store(
    path: &Path,
    workspace_label: &str,
) -> Result<L0MemoryStore, MemoryIoError> {
    if !path.exists() {
        return Ok(L0MemoryStore::new(workspace_label));
    }
    let raw = fs::read(path)?;
    Ok(L0MemoryStore::from_smem_bytes(&raw)?)
}

/// Atomically persists an [`L0MemoryStore`] to `path` (`tmp` + `sync_all` + `rename`).
pub fn save_memory_store_atomic(path: &Path, store: &L0MemoryStore) -> Result<(), MemoryIoError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bytes = store.to_smem_bytes();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("memory.smem");
    let tmp_name = format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        store.logical_clock()
    );
    let tmp_path = path.with_file_name(tmp_name);

    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Options controlling L0 -> L1 `.srk` promotion on disk.
#[derive(Clone, Debug)]
pub struct DiskPromoteConfig {
    pub min_hits: u16,
    pub include_unpinned: bool,
    pub prune_promoted: bool,
    pub auto_compact: bool,
}

impl Default for DiskPromoteConfig {
    fn default() -> Self {
        Self {
            min_hits: seark_core::l0_memory::DEFAULT_PROMOTE_MIN_HITS,
            include_unpinned: true,
            prune_promoted: false,
            auto_compact: false,
        }
    }
}

/// Report produced when promoting L0 memories to a standalone `.srk` file or store bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskPromoteReport {
    pub pack_id: String,
    pub output_path: PathBuf,
    pub active_rev: Option<String>,
    pub generation_id: u16,
    pub promoted_docs: u32,
    pub total_live_docs: u64,
    pub pruned_from_l0: usize,
    pub compacted: bool,
}

/// Promotes qualifying live entries from `store` into a standalone generation-0 `.srk` file at `out_srk`.
pub fn promote_l0_to_standalone_srk(
    store: &mut L0MemoryStore,
    out_srk: &Path,
    pack_id: &str,
    cfg: &DiskPromoteConfig,
    now_secs: u64,
) -> Result<DiskPromoteReport, MemoryIoError> {
    let clean_pack = if pack_id.trim().is_empty() {
        "seark-memory"
    } else {
        pack_id.trim()
    };
    let opts = MemoryPromoteOptions {
        pack_id_hash: xxh3_64(clean_pack.as_bytes()),
        generation_id: 0,
        min_hits: cfg.min_hits.max(1),
        include_unpinned: cfg.include_unpinned,
        default_scope_tag: clean_pack.to_owned(),
        ..MemoryPromoteOptions::default()
    };

    let art = store.build_promoted_srk(&opts, now_secs)?;
    if let Some(parent) = out_srk.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = out_srk.with_extension(format!("srk.tmp.{}", std::process::id()));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&art.srk_bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, out_srk)?;

    let verify_rep = crate::verify_single_srk(out_srk)?;
    let mut pruned = 0usize;
    if cfg.prune_promoted {
        for key_hash in &art.promoted_keys {
            if store.delete_by_hash(*key_hash) {
                pruned += 1;
            }
        }
    }

    Ok(DiskPromoteReport {
        pack_id: clean_pack.to_owned(),
        output_path: out_srk.to_path_buf(),
        active_rev: None,
        generation_id: 0,
        promoted_docs: art.num_docs,
        total_live_docs: verify_rep.live_docs,
        pruned_from_l0: pruned,
        compacted: false,
    })
}

/// Promotes qualifying live entries from `store` directly into `store_dir/<pack_id>`.
pub fn promote_l0_to_store_pack(
    store: &mut L0MemoryStore,
    store_dir: &Path,
    pack_id: &str,
    cfg: &DiskPromoteConfig,
    now_secs: u64,
) -> Result<DiskPromoteReport, MemoryIoError> {
    let clean_pack = pack_id.trim();
    validate_rev_slug(clean_pack)
        .map_err(|_| MemoryIoError::InvalidPackId(clean_pack.to_owned()))?;

    let pack_root = store_dir.join(clean_pack);
    let revs_dir = pack_root.join("revs");
    fs::create_dir_all(&revs_dir)?;

    let existing_active = read_active_rev(&pack_root).ok();

    if let Some(prev_rec) = existing_active {
        let prev_dir = revs_dir.join(&prev_rec.rev);
        let prev_base_path = prev_dir.join("base.srk");
        if !prev_base_path.is_file() {
            return Err(MemoryIoError::StorePromotion(format!(
                "active revision '{}' is missing base.srk",
                prev_rec.rev
            )));
        }

        let prev_deltas = collect_sorted_delta_files(&prev_dir)?;
        let prev_tb_path = prev_dir.join("tombstones.bin");
        let prev_bundle = VerifiedPackBundle::open_and_verify(
            &prev_base_path,
            &prev_deltas,
            prev_tb_path.is_file().then_some(prev_tb_path.as_path()),
        )?;

        let base_view = SrkView::parse(prev_bundle.base_bytes()).map_err(PackIoError::Srk)?;
        let mut max_gen = 0u16;
        for d in prev_bundle.deltas() {
            let dv = SrkView::parse(d.as_slice()).map_err(PackIoError::Srk)?;
            max_gen = max_gen.max(dv.header().generation_id);
        }
        if max_gen >= u16::MAX - 2 {
            return Err(MemoryIoError::StorePromotion(
                "pack has reached maximum delta generation; run compaction first".to_owned(),
            ));
        }
        let next_gen = max_gen + 1;

        let hdr = base_view.header();
        let opts = MemoryPromoteOptions {
            pack_id_hash: hdr.pack_id_hash,
            model_id_hash: hdr.model_id_hash,
            generation_id: next_gen,
            dense_dim: hdr.dense_dim,
            dense_quant: hdr.dense_quant,
            has_fine_dense: hdr.flags.has_fine_dense(),
            min_hits: cfg.min_hits.max(1),
            include_unpinned: cfg.include_unpinned,
            default_scope_tag: clean_pack.to_owned(),
        };
        let art = store.build_promoted_srk(&opts, now_secs)?;

        let base_rev_stem = prev_rec.rev.split("-m").next().unwrap_or(&prev_rec.rev);
        let new_rev = format!("{base_rev_stem}-m{}-{next_gen}", store.logical_clock());
        let staging_dir = revs_dir.join(format!("{new_rev}.staging_{}", std::process::id()));
        if staging_dir.exists() {
            clear_readonly_tree(&staging_dir);
            let _ = fs::remove_dir_all(&staging_dir);
        }
        fs::create_dir_all(&staging_dir)?;

        let staged_base = staging_dir.join("base.srk");
        link_or_copy(&prev_base_path, &staged_base)?;

        let mut staged_deltas = Vec::with_capacity(prev_deltas.len() + 1);
        for dp in &prev_deltas {
            let fname = dp.file_name().ok_or_else(|| {
                MemoryIoError::StorePromotion("invalid delta filename".to_owned())
            })?;
            let dst = staging_dir.join(fname);
            link_or_copy(dp, &dst)?;
            staged_deltas.push(dst);
        }
        let new_delta_path = staging_dir.join(format!("delta-{next_gen:04}.srk"));
        fs::write(&new_delta_path, &art.srk_bytes)?;
        staged_deltas.push(new_delta_path.clone());

        let mut delta_views = Vec::with_capacity(prev_bundle.deltas().len() + 1);
        for d in prev_bundle.deltas() {
            delta_views.push(SrkView::parse(d.as_slice()).map_err(PackIoError::Srk)?);
        }
        delta_views.push(SrkView::parse(&art.srk_bytes).map_err(PackIoError::Srk)?);
        let prev_tb_view = match prev_bundle.tombstone_bytes() {
            Some(tb) => Some(TombstoneFileView::parse(tb).map_err(PackIoError::Tombstone)?),
            None => None,
        };
        let next_tb_seq = prev_tb_view
            .as_ref()
            .map_or(1, |v| v.tombstone_seq().saturating_add(1));
        let pre_mount = PackMount::new(base_view, delta_views, prev_tb_view)
            .map_err(|e| MemoryIoError::StorePromotion(e.to_string()))?;
        let tb_bytes = build_upsert_tombstones(&pre_mount, next_tb_seq)
            .map_err(|e| MemoryIoError::StorePromotion(e.to_string()))?;
        let staged_tb = staging_dir.join("tombstones.bin");
        fs::write(&staged_tb, &tb_bytes)?;

        let verified = VerifiedPackBundle::open_and_verify(
            &staged_base,
            &staged_deltas,
            Some(staged_tb.as_path()),
        )?;

        let mut final_live_docs = verified.report().live_docs;
        let mut final_base_b3 = prev_rec.base_blake3_hex.clone();
        let mut final_gen = next_gen;
        let mut compacted = false;

        if cfg.auto_compact && verified.report().compaction_needed {
            let bv = SrkView::parse(verified.base_bytes()).map_err(PackIoError::Srk)?;
            let mut dvs = Vec::with_capacity(verified.deltas().len());
            for d in verified.deltas() {
                dvs.push(SrkView::parse(d.as_slice()).map_err(PackIoError::Srk)?);
            }
            let tv = match verified.tombstone_bytes() {
                Some(tb) => Some(TombstoneFileView::parse(tb).map_err(PackIoError::Tombstone)?),
                None => None,
            };
            let cmount = PackMount::new(bv, dvs, tv)
                .map_err(|e| MemoryIoError::StorePromotion(e.to_string()))?;
            let comp = compact_pack_mount(&cmount, &CompactionOptions::default())
                .map_err(|e| MemoryIoError::StorePromotion(e.to_string()))?;
            drop(verified);
            drop(prev_bundle);

            for dp in &staged_deltas {
                let _ = fs::remove_file(dp);
            }
            let _ = fs::remove_file(&staged_tb);
            let _ = fs::remove_file(&staged_base);
            fs::write(&staged_base, &comp.srk_bytes)?;
            let recheck = VerifiedPackBundle::open_and_verify(&staged_base, &[], None)?;
            final_live_docs = recheck.report().live_docs;
            final_base_b3 = hex_32(&blake3_hash(&comp.srk_bytes));
            final_gen = 0;
            compacted = true;
        } else {
            drop(verified);
            drop(prev_bundle);
        }

        let _ = set_file_readonly(&staged_base);
        if !compacted {
            let _ = set_file_readonly(&new_delta_path);
            let _ = set_file_readonly(&staged_tb);
        }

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
                catalog_epoch: prev_rec.catalog_epoch,
            },
        )?;

        let mut pruned = 0usize;
        if cfg.prune_promoted {
            for key_hash in &art.promoted_keys {
                if store.delete_by_hash(*key_hash) {
                    pruned += 1;
                }
            }
        }

        Ok(DiskPromoteReport {
            pack_id: clean_pack.to_owned(),
            output_path: final_rev_dir,
            active_rev: Some(new_rev),
            generation_id: final_gen,
            promoted_docs: art.num_docs,
            total_live_docs: final_live_docs,
            pruned_from_l0: pruned,
            compacted,
        })
    } else {
        let opts = MemoryPromoteOptions {
            pack_id_hash: xxh3_64(clean_pack.as_bytes()),
            generation_id: 0,
            min_hits: cfg.min_hits.max(1),
            include_unpinned: cfg.include_unpinned,
            default_scope_tag: clean_pack.to_owned(),
            ..MemoryPromoteOptions::default()
        };
        let art = store.build_promoted_srk(&opts, now_secs)?;
        let new_rev = format!("local-m{}", store.logical_clock().max(1));
        let staging_dir = revs_dir.join(format!("{new_rev}.staging_{}", std::process::id()));
        if staging_dir.exists() {
            clear_readonly_tree(&staging_dir);
            let _ = fs::remove_dir_all(&staging_dir);
        }
        fs::create_dir_all(&staging_dir)?;

        let staged_base = staging_dir.join("base.srk");
        fs::write(&staged_base, &art.srk_bytes)?;
        let verified = VerifiedPackBundle::open_and_verify(&staged_base, &[], None)?;
        let live_docs = verified.report().live_docs;
        drop(verified);
        let _ = set_file_readonly(&staged_base);

        let final_rev_dir = revs_dir.join(&new_rev);
        if final_rev_dir.exists() {
            clear_readonly_tree(&final_rev_dir);
            fs::remove_dir_all(&final_rev_dir)?;
        }
        fs::rename(&staging_dir, &final_rev_dir)?;

        let base_b3 = hex_32(&blake3_hash(&art.srk_bytes));
        write_active_rev_atomic(
            &pack_root,
            &ActiveRevRecord {
                rev: new_rev.clone(),
                base_blake3_hex: base_b3,
                catalog_epoch: 1,
            },
        )?;

        let mut pruned = 0usize;
        if cfg.prune_promoted {
            for key_hash in &art.promoted_keys {
                if store.delete_by_hash(*key_hash) {
                    pruned += 1;
                }
            }
        }

        Ok(DiskPromoteReport {
            pack_id: clean_pack.to_owned(),
            output_path: final_rev_dir,
            active_rev: Some(new_rev),
            generation_id: 0,
            promoted_docs: art.num_docs,
            total_live_docs: live_docs,
            pruned_from_l0: pruned,
            compacted: false,
        })
    }
}

fn collect_sorted_delta_files(rev_dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut deltas: Vec<(u16, PathBuf)> = Vec::new();
    for entry in fs::read_dir(rev_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if let Some(num_str) = s
            .strip_prefix("delta-")
            .and_then(|r| r.strip_suffix(".srk"))
            && let Ok(gen_id) = num_str.parse::<u16>()
            && gen_id > 0
        {
            deltas.push((gen_id, entry.path()));
        }
    }
    deltas.sort_by_key(|(g, _)| *g);
    Ok(deltas.into_iter().map(|(_, p)| p).collect())
}

fn link_or_copy(src: &Path, dst: &Path) -> io::Result<()> {
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst)?;
    }
    Ok(())
}

fn hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::list_store_packs_fast;
    use seark_core::l0_memory::MemoryEntryInput;
    use seark_core::l1_engine::{SearchKernels, SearchParams, search_packs_with_kernels};

    fn test_temp_dir(tag: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("seark_mem_io_{tag}_{}", std::process::id()));
        if dir.exists() {
            clear_readonly_tree(&dir);
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn atomic_smem_persistence_and_two_generation_store_delta_promotion() {
        let dir = test_temp_dir("promote_store");
        let smem_path = dir.join("workspace.smem");
        let store_dir = dir.join("store");
        let t0 = 1_750_000_000u64;

        let mut mem = load_or_init_memory_store(&smem_path, "proj-a").unwrap();
        mem.upsert(
            MemoryEntryInput {
                key: "https://docs.rs/seark/0.3.0/seark_core/budget/index.html".to_owned(),
                anchor: "fn.pack_search_hits".to_owned(),
                title: "pack_search_hits initial note".to_owned(),
                body: "Initial draft note on token-budget packing.".to_owned(),
                scope_tag: "seark".to_owned(),
                doc_type: "fn".to_owned(),
                ttl_secs: Some(3600),
                pinned: true,
            },
            t0,
        );
        save_memory_store_atomic(&smem_path, &mem).unwrap();

        let mut reloaded = load_or_init_memory_store(&smem_path, "proj-a").unwrap();
        let rep0 = promote_l0_to_store_pack(
            &mut reloaded,
            &store_dir,
            "project-notes",
            &DiskPromoteConfig {
                prune_promoted: true,
                ..DiskPromoteConfig::default()
            },
            t0 + 10,
        )
        .unwrap();
        assert_eq!(rep0.generation_id, 0);
        assert_eq!(rep0.promoted_docs, 1);
        assert_eq!(rep0.total_live_docs, 1);
        assert_eq!(rep0.pruned_from_l0, 1);
        save_memory_store_atomic(&smem_path, &reloaded).unwrap();

        let mut sess2 = load_or_init_memory_store(&smem_path, "proj-a").unwrap();
        assert_eq!(sess2.stats(t0 + 20).live_entries, 0);

        sess2.upsert(
            MemoryEntryInput {
                key: "https://docs.rs/seark/0.3.0/seark_core/budget/index.html".to_owned(),
                anchor: "fn.pack_search_hits".to_owned(),
                title: "pack_search_hits verified P7 bound".to_owned(),
                body: "Verified: pack_search_hits guarantees packed_tokens <= budget_tokens."
                    .to_owned(),
                scope_tag: "seark".to_owned(),
                doc_type: "fn".to_owned(),
                ttl_secs: Some(3600),
                pinned: true,
            },
            t0 + 30,
        );
        for step in [40u64, 50u64] {
            sess2.upsert(
                MemoryEntryInput {
                    key: "seark_core::l0_memory::compute_ttl_decay_q16".to_owned(),
                    anchor: String::new(),
                    title: "compute_ttl_decay_q16 Q0.16 fixed-point invariant".to_owned(),
                    body: "Q0.16 TTL decay avoids floating point and expires cleanly to 0."
                        .to_owned(),
                    scope_tag: "seark".to_owned(),
                    doc_type: "fn".to_owned(),
                    ttl_secs: Some(3600),
                    pinned: false,
                },
                t0 + step,
            );
        }

        let rep1 = promote_l0_to_store_pack(
            &mut sess2,
            &store_dir,
            "project-notes",
            &DiskPromoteConfig {
                min_hits: 2,
                include_unpinned: true,
                prune_promoted: true,
                auto_compact: false,
            },
            t0 + 60,
        )
        .unwrap();
        assert_eq!(rep1.generation_id, 1);
        assert_eq!(rep1.promoted_docs, 2);
        assert_eq!(rep1.total_live_docs, 2);

        let mounted = list_store_packs_fast(&store_dir).unwrap();
        assert_eq!(mounted.len(), 1);
        let b = &mounted[0].bundle;
        let base_v = SrkView::parse(b.base_bytes()).unwrap();
        let delta_vs: Vec<SrkView<'_>> = b
            .deltas()
            .iter()
            .map(|d| SrkView::parse(d.as_slice()).unwrap())
            .collect();
        let tb_v = b
            .tombstone_bytes()
            .map(|tb| TombstoneFileView::parse(tb).unwrap());
        let pm = PackMount::new(base_v, delta_vs, tb_v).unwrap();
        let res = search_packs_with_kernels(
            &[pm],
            &SearchParams {
                query: "パックサーチヒッツ".to_owned(),
                top_k: 5,
                max_per_url: 2,
                now_epoch_days: 20_500,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        assert!(!res.hits.is_empty());
        assert_eq!(res.hits[0].meta.title, "pack_search_hits verified P7 bound");

        clear_readonly_tree(&dir);
        let _ = fs::remove_dir_all(&dir);
    }
}
