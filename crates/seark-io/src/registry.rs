// SPDX-License-Identifier: MIT OR Apache-2.0
//! `seark-registry` (`catalog.toml` + `catalog.toml.minisig` + `packs/<id>.toml`)
//! parser, Ed25519 signature & monotonic `catalog_epoch` verifier, Hugging Face Hub
//! 40-char `hf_rev` artifact resolver, BLAKE3 auditor, and privilege-free 3-OS atomic
//! `ACTIVE_REV` store synchronizer (`#![forbid(unsafe_code)]`).

use std::env;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use seark_core::compaction::{CompactionOptions, compact_pack_mount};
use seark_core::ed25519::{Ed25519Error, verify_minisign_str};
use seark_core::hash::blake3_hash;
use seark_core::l1_engine::PackMount;
use seark_core::srk_format::SrkView;
use seark_core::tombstone::TombstoneFileView;

use crate::fetcher::{
    FetchError, GroundingFetcher, MAX_REGISTRY_ARTIFACT_BYTES, StdDnsResolver, StdHttpTransport,
};
use crate::{
    ACTIVE_REV_FILENAME, ActiveRevRecord, PackIoError, VerifiedPackBundle, read_active_rev,
    set_file_readonly, validate_blake3_hex, validate_rev_slug, write_active_rev_atomic,
};

/// Official GitHub `seark-registry` raw base URL (`docs/SPEC.md` Section 5.1).
pub const DEFAULT_REGISTRY_URL: &str =
    "https://raw.githubusercontent.com/mikan-919/seark-registry/main";

/// Pinned official Minisign/Ed25519 public key for [`DEFAULT_REGISTRY_URL`] (`SEARK001`).
pub const DEFAULT_REGISTRY_PUBKEY: &str =
    "RWRTRUFSSzAwMQwjABVPgXqUGx2KUYCNqh+p+YTEOGiDlglkdK/OyGJ4";

/// Default Hugging Face Hub base endpoint for immutable `hf_rev` dataset resolution.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

/// Default Hugging Face Hub Dataset repository hosting official `.srk` packs.
pub const DEFAULT_HF_DATASET_REPO: &str = "mikan-919/seark-packs";

/// Resolves the target registry URL or local directory path (`explicit` > `SEARK_REGISTRY_URL` > [`DEFAULT_REGISTRY_URL`]).
#[must_use]
pub fn resolve_registry_location(explicit: Option<&str>) -> String {
    if let Some(s) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_owned();
    }
    if let Ok(env_val) = env::var("SEARK_REGISTRY_URL") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    DEFAULT_REGISTRY_URL.to_owned()
}

/// Resolves the 3-OS default local pack store directory (`SEARK_STORE_DIR` > OS user data dir).
#[must_use]
pub fn default_store_dir() -> PathBuf {
    if let Ok(override_dir) = env::var("SEARK_STORE_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if cfg!(windows) {
        if let Ok(local_app_data) = env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            return PathBuf::from(local_app_data).join("seark").join("store");
        }
        if let Ok(profile) = env::var("USERPROFILE")
            && !profile.trim().is_empty()
        {
            return PathBuf::from(profile)
                .join("AppData")
                .join("Local")
                .join("seark")
                .join("store");
        }
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("seark").join("store");
    }
    if let Ok(home) = env::var("HOME")
        && !home.trim().is_empty()
    {
        if cfg!(target_os = "macos") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("seark")
                .join("store");
        }
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("seark")
            .join("store");
    }
    PathBuf::from(".seark-store")
}

/// Errors produced during registry catalog parsing, signature verification, or store sync.
#[derive(Debug)]
pub enum RegistrySyncError {
    Io(io::Error),
    Fetch(FetchError),
    Signature(Ed25519Error),
    PackIo(PackIoError),
    ManifestParse(String),
    SignatureRequired,
    PackNotInCatalog(String),
    CatalogEpochRollback {
        pack_id: String,
        current: u64,
        incoming: u64,
    },
    ArtifactBlake3Mismatch {
        artifact: String,
        expected: String,
        actual: String,
    },
    CompactionFailed(String),
}

impl fmt::Display for RegistrySyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "registry I/O error: {e}"),
            Self::Fetch(e) => write!(f, "registry fetch error: {e}"),
            Self::Signature(e) => write!(f, "catalog signature error: {e}"),
            Self::PackIo(e) => write!(f, "pack bundle verification error: {e}"),
            Self::ManifestParse(msg) => write!(f, "manifest parse error: {msg}"),
            Self::SignatureRequired => {
                write!(
                    f,
                    "catalog.toml.minisig verification is required (--pubkey)"
                )
            }
            Self::PackNotInCatalog(id) => write!(f, "pack '{id}' not found in catalog.toml"),
            Self::CatalogEpochRollback {
                pack_id,
                current,
                incoming,
            } => write!(
                f,
                "catalog_epoch rollback rejected for '{pack_id}': active={current}, incoming={incoming}"
            ),
            Self::ArtifactBlake3Mismatch {
                artifact,
                expected,
                actual,
            } => write!(
                f,
                "BLAKE3 mismatch for '{artifact}': expected {expected}, got {actual}"
            ),
            Self::CompactionFailed(msg) => write!(f, "auto-compaction failed: {msg}"),
        }
    }
}

impl std::error::Error for RegistrySyncError {}

impl From<io::Error> for RegistrySyncError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<FetchError> for RegistrySyncError {
    fn from(value: FetchError) -> Self {
        Self::Fetch(value)
    }
}

impl From<Ed25519Error> for RegistrySyncError {
    fn from(value: Ed25519Error) -> Self {
        Self::Signature(value)
    }
}

impl From<PackIoError> for RegistrySyncError {
    fn from(value: PackIoError) -> Self {
        Self::PackIo(value)
    }
}

/// Entry inside `catalog.toml` `[[packs]]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogPackRef {
    pub id: String,
    pub manifest: String,
    pub latest_rev: String,
    pub channel: String,
    pub description: String,
}

/// Parsed top-level `catalog.toml` (`docs/SPEC.md` Section 5.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogManifest {
    pub catalog_epoch: u64,
    pub registry_name: String,
    pub packs: Vec<CatalogPackRef>,
}

/// Delta overlay descriptor inside `packs/<pack_id>.toml` `[[deltas]]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaArtifactSpec {
    pub gen_id: u16,
    pub file: String,
    pub blake3: String,
}

/// Parsed per-pack manifest `packs/<pack_id>.toml` (`docs/SPEC.md` Section 5.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackManifest {
    pub pack_id: String,
    pub hf_repo: Option<String>,
    pub hf_prefix: Option<String>,
    pub hf_rev: String,
    pub source_license: String,
    pub mode: String,
    pub base_file: String,
    pub base_blake3: String,
    pub tombstones_file: Option<String>,
    pub tombstones_blake3: Option<String>,
    pub scope_tags: Vec<String>,
    pub ecosystem_bindings: Vec<String>,
    pub deltas: Vec<DeltaArtifactSpec>,
}

struct PendingCatalogPack {
    id: Option<String>,
    manifest: Option<String>,
    latest_rev: Option<String>,
    channel: String,
    description: String,
}

/// Parses and validates `catalog.toml`.
pub fn parse_catalog_toml(raw: &str) -> Result<CatalogManifest, RegistrySyncError> {
    let mut catalog_epoch: Option<u64> = None;
    let mut registry_name = String::from("seark-registry");
    let mut packs: Vec<CatalogPackRef> = Vec::new();
    let mut cur_pack: Option<PendingCatalogPack> = None;

    for (line_no, raw_line) in raw.lines().enumerate() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[packs]]" {
            if let Some(done) = cur_pack.take() {
                packs.push(finalize_catalog_pack(done, line_no + 1)?);
            }
            cur_pack = Some(PendingCatalogPack {
                id: None,
                manifest: None,
                latest_rev: None,
                channel: "stable".to_owned(),
                description: String::new(),
            });
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(RegistrySyncError::ManifestParse(format!(
                "catalog.toml:{}: expected key = value",
                line_no + 1
            )));
        };
        let key = k_raw.trim();
        let val = v_raw.trim();

        if let Some(ref mut p) = cur_pack {
            match key {
                "id" => p.id = Some(parse_toml_str(val, line_no + 1)?),
                "manifest" => p.manifest = Some(parse_toml_str(val, line_no + 1)?),
                "latest_rev" => p.latest_rev = Some(parse_toml_str(val, line_no + 1)?),
                "channel" => p.channel = parse_toml_str(val, line_no + 1)?,
                "description" => p.description = parse_toml_str(val, line_no + 1)?,
                _ => {}
            }
        } else {
            match key {
                "catalog_epoch" => {
                    catalog_epoch = Some(val.parse::<u64>().map_err(|_| {
                        RegistrySyncError::ManifestParse(format!(
                            "catalog.toml:{}: invalid catalog_epoch",
                            line_no + 1
                        ))
                    })?);
                }
                "registry_name" => registry_name = parse_toml_str(val, line_no + 1)?,
                _ => {}
            }
        }
    }
    if let Some(done) = cur_pack.take() {
        packs.push(finalize_catalog_pack(done, 0)?);
    }

    let catalog_epoch = catalog_epoch.ok_or_else(|| {
        RegistrySyncError::ManifestParse("catalog.toml missing required catalog_epoch".to_owned())
    })?;
    Ok(CatalogManifest {
        catalog_epoch,
        registry_name,
        packs,
    })
}

fn finalize_catalog_pack(
    pending: PendingCatalogPack,
    line_no: usize,
) -> Result<CatalogPackRef, RegistrySyncError> {
    let id = pending.id.ok_or_else(|| {
        RegistrySyncError::ManifestParse(format!("catalog.toml:{line_no}: [[packs]] missing id"))
    })?;
    validate_rev_slug(&id)
        .map_err(|e| RegistrySyncError::ManifestParse(format!("invalid pack id '{id}': {e}")))?;
    let manifest = pending
        .manifest
        .unwrap_or_else(|| format!("packs/{id}.toml"));
    if manifest.contains("..") || manifest.starts_with('/') || manifest.contains('\\') {
        return Err(RegistrySyncError::ManifestParse(format!(
            "unsafe manifest path '{manifest}'"
        )));
    }
    let latest_rev = pending.latest_rev.unwrap_or_default();
    if !latest_rev.is_empty() {
        validate_rev_slug(&latest_rev).map_err(|e| {
            RegistrySyncError::ManifestParse(format!("invalid latest_rev '{latest_rev}': {e}"))
        })?;
    }
    Ok(CatalogPackRef {
        id,
        manifest,
        latest_rev,
        channel: pending.channel,
        description: pending.description,
    })
}

/// Parses and validates `packs/<pack_id>.toml`.
pub fn parse_pack_manifest_toml(raw: &str) -> Result<PackManifest, RegistrySyncError> {
    let mut pack_id: Option<String> = None;
    let mut hf_repo: Option<String> = None;
    let mut hf_prefix: Option<String> = None;
    let mut hf_rev: Option<String> = None;
    let mut source_license = String::from("MIT OR Apache-2.0");
    let mut mode = String::from("embed_url_only");
    let mut base_file = String::from("base.srk");
    let mut base_blake3: Option<String> = None;
    let mut tombstones_file: Option<String> = None;
    let mut tombstones_blake3: Option<String> = None;
    let mut scope_tags: Vec<String> = Vec::new();
    let mut ecosystem_bindings: Vec<String> = Vec::new();
    let mut deltas: Vec<DeltaArtifactSpec> = Vec::new();
    let mut cur_delta: Option<(Option<u16>, Option<String>, Option<String>)> = None;

    for (line_no, raw_line) in raw.lines().enumerate() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[deltas]]" {
            if let Some(d) = cur_delta.take() {
                deltas.push(finalize_delta_spec(d, line_no + 1)?);
            }
            cur_delta = Some((None, None, None));
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(RegistrySyncError::ManifestParse(format!(
                "pack manifest:{}: expected key = value",
                line_no + 1
            )));
        };
        let key = k_raw.trim();
        let val = v_raw.trim();

        if let Some(ref mut d) = cur_delta {
            match key {
                "gen_id" => {
                    d.0 = Some(val.parse::<u16>().map_err(|_| {
                        RegistrySyncError::ManifestParse(format!(
                            "pack manifest:{}: invalid delta gen_id",
                            line_no + 1
                        ))
                    })?);
                }
                "file" => d.1 = Some(parse_toml_str(val, line_no + 1)?),
                "blake3" => d.2 = Some(parse_toml_str(val, line_no + 1)?),
                _ => {}
            }
        } else {
            match key {
                "pack_id" => pack_id = Some(parse_toml_str(val, line_no + 1)?),
                "hf_repo" => hf_repo = Some(parse_toml_str(val, line_no + 1)?),
                "hf_prefix" => hf_prefix = Some(parse_toml_str(val, line_no + 1)?),
                "hf_rev" => hf_rev = Some(parse_toml_str(val, line_no + 1)?),
                "source_license" => source_license = parse_toml_str(val, line_no + 1)?,
                "mode" => mode = parse_toml_str(val, line_no + 1)?,
                "base_file" => base_file = parse_toml_str(val, line_no + 1)?,
                "base_blake3" => base_blake3 = Some(parse_toml_str(val, line_no + 1)?),
                "tombstones_file" => tombstones_file = Some(parse_toml_str(val, line_no + 1)?),
                "tombstones_blake3" => tombstones_blake3 = Some(parse_toml_str(val, line_no + 1)?),
                "scope_tags" => scope_tags = parse_toml_str_array(val, line_no + 1)?,
                "ecosystem_bindings" => {
                    ecosystem_bindings = parse_toml_str_array(val, line_no + 1)?
                }
                _ => {}
            }
        }
    }
    if let Some(d) = cur_delta.take() {
        deltas.push(finalize_delta_spec(d, 0)?);
    }

    let pack_id = pack_id.ok_or_else(|| {
        RegistrySyncError::ManifestParse("pack manifest missing pack_id".to_owned())
    })?;
    validate_rev_slug(&pack_id)
        .map_err(|e| RegistrySyncError::ManifestParse(format!("invalid pack_id: {e}")))?;

    let hf_rev = hf_rev.ok_or_else(|| {
        RegistrySyncError::ManifestParse("pack manifest missing hf_rev".to_owned())
    })?;
    validate_rev_slug(&hf_rev)
        .map_err(|e| RegistrySyncError::ManifestParse(format!("invalid hf_rev: {e}")))?;

    if let Some(ref repo) = hf_repo {
        validate_hf_repo_id(repo)?;
        if !is_40_char_hex_commit(&hf_rev) {
            return Err(RegistrySyncError::ManifestParse(format!(
                "hf_rev '{hf_rev}' must be a 40-character hexadecimal Git commit SHA when hf_repo is specified"
            )));
        }
    }
    if let Some(ref prefix) = hf_prefix {
        validate_safe_rel_prefix(prefix)?;
    }

    validate_safe_filename(&base_file)?;
    let base_blake3 = base_blake3.ok_or_else(|| {
        RegistrySyncError::ManifestParse("pack manifest missing base_blake3".to_owned())
    })?;
    validate_blake3_hex(&base_blake3)
        .map_err(|e| RegistrySyncError::ManifestParse(format!("invalid base_blake3: {e}")))?;

    if !matches!(mode.as_str(), "embed_url_only" | "full_text") {
        return Err(RegistrySyncError::ManifestParse(format!(
            "invalid mode '{mode}' (expected embed_url_only or full_text)"
        )));
    }

    if let Some(ref tf) = tombstones_file {
        validate_safe_filename(tf)?;
        let tb_b3 = tombstones_blake3.as_ref().ok_or_else(|| {
            RegistrySyncError::ManifestParse(
                "tombstones_blake3 required when tombstones_file is set".to_owned(),
            )
        })?;
        validate_blake3_hex(tb_b3).map_err(|e| {
            RegistrySyncError::ManifestParse(format!("invalid tombstones_blake3: {e}"))
        })?;
    }

    deltas.sort_by_key(|d| d.gen_id);
    let mut prev_gen = 0u16;
    for d in &deltas {
        if d.gen_id == 0 || d.gen_id <= prev_gen {
            return Err(RegistrySyncError::ManifestParse(
                "delta gen_id must be >= 1 and strictly ascending".to_owned(),
            ));
        }
        prev_gen = d.gen_id;
    }

    Ok(PackManifest {
        pack_id,
        hf_repo,
        hf_prefix,
        hf_rev,
        source_license,
        mode,
        base_file,
        base_blake3,
        tombstones_file,
        tombstones_blake3,
        scope_tags,
        ecosystem_bindings,
        deltas,
    })
}

/// Returns `true` iff `s` is a 40-character ASCII hexadecimal Git commit hash (`docs/SPEC.md` 5.1).
#[must_use]
pub fn is_40_char_hex_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn validate_hf_repo_id(repo: &str) -> Result<(), RegistrySyncError> {
    let Some((owner, name)) = repo.split_once('/') else {
        return Err(RegistrySyncError::ManifestParse(format!(
            "invalid hf_repo '{repo}': expected '<owner>/<dataset>'"
        )));
    };
    let valid_seg = |seg: &str| {
        !seg.is_empty()
            && !seg.contains("..")
            && !seg.starts_with('.')
            && !seg.ends_with('.')
            && !seg.contains('/')
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    };
    if !valid_seg(owner) || !valid_seg(name) {
        return Err(RegistrySyncError::ManifestParse(format!(
            "unsafe or malformed hf_repo '{repo}'"
        )));
    }
    Ok(())
}

fn validate_safe_rel_prefix(prefix: &str) -> Result<(), RegistrySyncError> {
    if prefix.is_empty() {
        return Ok(());
    }
    if prefix.contains("..")
        || prefix.starts_with('/')
        || prefix.ends_with('/')
        || prefix.contains('\\')
    {
        return Err(RegistrySyncError::ManifestParse(format!(
            "unsafe hf_prefix '{prefix}'"
        )));
    }
    for seg in prefix.split('/') {
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(RegistrySyncError::ManifestParse(format!(
                "unsafe hf_prefix segment in '{prefix}'"
            )));
        }
    }
    Ok(())
}

/// Builds an immutable Hugging Face Hub Dataset `resolve/<40-char-hf_rev>` download URL.
#[must_use]
pub fn resolve_hf_artifact_url(
    hf_endpoint: &str,
    hf_repo: &str,
    hf_rev: &str,
    hf_prefix: Option<&str>,
    pack_id: &str,
    file_name: &str,
) -> String {
    let base = hf_endpoint.trim_end_matches('/');
    let prefix = hf_prefix.unwrap_or(pack_id).trim_matches('/');
    if prefix.is_empty() {
        format!("{base}/datasets/{hf_repo}/resolve/{hf_rev}/{file_name}")
    } else {
        format!("{base}/datasets/{hf_repo}/resolve/{hf_rev}/{prefix}/{file_name}")
    }
}

fn finalize_delta_spec(
    tuple: (Option<u16>, Option<String>, Option<String>),
    line_no: usize,
) -> Result<DeltaArtifactSpec, RegistrySyncError> {
    let gen_id = tuple.0.ok_or_else(|| {
        RegistrySyncError::ManifestParse(format!("[[deltas]] at line {line_no} missing gen_id"))
    })?;
    let file = tuple.1.unwrap_or_else(|| format!("delta-{gen_id:04}.srk"));
    validate_safe_filename(&file)?;
    let blake3 = tuple.2.ok_or_else(|| {
        RegistrySyncError::ManifestParse(format!("[[deltas]] at line {line_no} missing blake3"))
    })?;
    validate_blake3_hex(&blake3)
        .map_err(|e| RegistrySyncError::ManifestParse(format!("invalid delta blake3: {e}")))?;
    Ok(DeltaArtifactSpec {
        gen_id,
        file,
        blake3,
    })
}

fn validate_safe_filename(name: &str) -> Result<(), RegistrySyncError> {
    if name.is_empty()
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(RegistrySyncError::ManifestParse(format!(
            "unsafe artifact filename '{name}'"
        )));
    }
    Ok(())
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_str(val: &str, line_no: usize) -> Result<String, RegistrySyncError> {
    let t = val.trim();
    if t.len() < 2 || !t.starts_with('"') || !t.ends_with('"') {
        return Err(RegistrySyncError::ManifestParse(format!(
            "line {line_no}: expected quoted string, got '{t}'"
        )));
    }
    Ok(t[1..t.len() - 1]
        .replace("\\\"", "\"")
        .replace("\\\\", "\\"))
}

fn parse_toml_str_array(val: &str, line_no: usize) -> Result<Vec<String>, RegistrySyncError> {
    let t = val.trim();
    if !t.starts_with('[') || !t.ends_with(']') {
        return Err(RegistrySyncError::ManifestParse(format!(
            "line {line_no}: expected array [...], got '{t}'"
        )));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|item| parse_toml_str(item.trim(), line_no))
        .collect()
}

/// Formats a 32-byte BLAKE3 digest as 64 lowercase hexadecimal ASCII characters.
#[must_use]
pub fn hex_encode_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// ============================================================================
// Pluggable Registry Sources (Local Mirror & HTTP Mirror)
// ============================================================================

/// Source capable of fetching `catalog.toml`, `catalog.toml.minisig`, per-pack
/// manifests, and binary `.srk` / `tombstones.bin` artifacts.
pub trait RegistrySource {
    fn fetch_catalog(&mut self) -> Result<Vec<u8>, RegistrySyncError>;
    fn fetch_catalog_minisig(&mut self) -> Result<Option<String>, RegistrySyncError>;
    fn fetch_pack_manifest(&mut self, manifest_rel: &str) -> Result<String, RegistrySyncError>;
    fn fetch_artifact(
        &mut self,
        manifest: &PackManifest,
        file_name: &str,
    ) -> Result<Vec<u8>, RegistrySyncError>;
}

/// Filesystem directory mirror of `seark-registry` + pack artifacts.
pub struct LocalDirRegistrySource {
    root: PathBuf,
}

impl LocalDirRegistrySource {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

impl RegistrySource for LocalDirRegistrySource {
    fn fetch_catalog(&mut self) -> Result<Vec<u8>, RegistrySyncError> {
        Ok(fs::read(self.root.join("catalog.toml"))?)
    }

    fn fetch_catalog_minisig(&mut self) -> Result<Option<String>, RegistrySyncError> {
        let p = self.root.join("catalog.toml.minisig");
        if p.is_file() {
            Ok(Some(fs::read_to_string(p)?))
        } else {
            Ok(None)
        }
    }

    fn fetch_pack_manifest(&mut self, manifest_rel: &str) -> Result<String, RegistrySyncError> {
        Ok(fs::read_to_string(self.root.join(manifest_rel))?)
    }

    fn fetch_artifact(
        &mut self,
        manifest: &PackManifest,
        file_name: &str,
    ) -> Result<Vec<u8>, RegistrySyncError> {
        let pack_id = &manifest.pack_id;
        let hf_rev = &manifest.hf_rev;
        let rev_scoped = self
            .root
            .join("blobs")
            .join(pack_id)
            .join(hf_rev)
            .join(file_name);
        if rev_scoped.is_file() {
            return Ok(fs::read(rev_scoped)?);
        }
        let direct = self.root.join(pack_id).join(hf_rev).join(file_name);
        if direct.is_file() {
            return Ok(fs::read(direct)?);
        }
        Ok(fs::read(self.root.join(file_name))?)
    }
}

/// HTTPS / HTTP registry source backed by Pure-Rust `rustls` + P5 SSRF-guarded [`GroundingFetcher`].
/// Fetches `catalog.toml` + `packs/<id>.toml` from `seark-registry` and resolves `.srk`
/// artifacts from Hugging Face Hub (`datasets/<hf_repo>/resolve/<40-char-hf_rev>/...`).
pub struct HttpRegistrySource {
    base_url: String,
    hf_endpoint: String,
    fetcher: GroundingFetcher<StdDnsResolver, StdHttpTransport>,
}

impl HttpRegistrySource {
    #[must_use]
    pub fn new(base_url: &str) -> Self {
        let hf_endpoint = env::var("SEARK_HF_ENDPOINT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            hf_endpoint: hf_endpoint.trim_end_matches('/').to_owned(),
            fetcher: GroundingFetcher::for_registry(),
        }
    }

    #[must_use]
    pub fn with_hf_endpoint(mut self, hf_endpoint: &str) -> Self {
        self.hf_endpoint = hf_endpoint.trim_end_matches('/').to_owned();
        self
    }
}

impl RegistrySource for HttpRegistrySource {
    fn fetch_catalog(&mut self) -> Result<Vec<u8>, RegistrySyncError> {
        let url = format!("{}/catalog.toml", self.base_url);
        Ok(self.fetcher.fetch_registry_bytes(&url, 1024 * 1024)?)
    }

    fn fetch_catalog_minisig(&mut self) -> Result<Option<String>, RegistrySyncError> {
        let url = format!("{}/catalog.toml.minisig", self.base_url);
        match self.fetcher.fetch_registry_bytes(&url, 16 * 1024) {
            Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
            Err(FetchError::HttpStatus(404)) => Ok(None),
            Err(e) => Err(RegistrySyncError::Fetch(e)),
        }
    }

    fn fetch_pack_manifest(&mut self, manifest_rel: &str) -> Result<String, RegistrySyncError> {
        let url = format!("{}/{}", self.base_url, manifest_rel.trim_start_matches('/'));
        let bytes = self.fetcher.fetch_registry_bytes(&url, 1024 * 1024)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn fetch_artifact(
        &mut self,
        manifest: &PackManifest,
        file_name: &str,
    ) -> Result<Vec<u8>, RegistrySyncError> {
        let effective_hf_repo = manifest.hf_repo.as_deref().or({
            if self.base_url == DEFAULT_REGISTRY_URL {
                Some(DEFAULT_HF_DATASET_REPO)
            } else {
                None
            }
        });
        let url = if let Some(hf_repo) = effective_hf_repo {
            if !is_40_char_hex_commit(&manifest.hf_rev) {
                return Err(RegistrySyncError::ManifestParse(format!(
                    "hf_rev '{}' must be a 40-char hex commit SHA for Hugging Face Hub resolution",
                    manifest.hf_rev
                )));
            }
            resolve_hf_artifact_url(
                &self.hf_endpoint,
                hf_repo,
                &manifest.hf_rev,
                manifest.hf_prefix.as_deref(),
                &manifest.pack_id,
                file_name,
            )
        } else {
            format!(
                "{}/blobs/{}/{}/{}",
                self.base_url, manifest.pack_id, manifest.hf_rev, file_name
            )
        };
        Ok(self
            .fetcher
            .fetch_registry_bytes(&url, MAX_REGISTRY_ARTIFACT_BYTES)?)
    }
}

/// Summary entry returned by [`list_remote_registry_packs`] for `seark registry list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemotePackListing {
    pub pack_id: String,
    pub channel: String,
    pub latest_rev: String,
    pub local_active_rev: Option<String>,
    pub status: &'static str,
    pub description: String,
}

/// Fetches and cryptographically verifies `catalog.toml` from `source`, comparing available
/// remote packs against the optional local `store_dir`.
pub fn list_remote_registry_packs<S: RegistrySource>(
    source: &mut S,
    store_dir: Option<&Path>,
    trusted_pubkey: Option<&str>,
    require_signature: bool,
) -> Result<(CatalogManifest, Vec<RemotePackListing>), RegistrySyncError> {
    let catalog_bytes = source.fetch_catalog()?;
    if let Some(pubkey) = trusted_pubkey {
        let minisig = source
            .fetch_catalog_minisig()?
            .ok_or(RegistrySyncError::SignatureRequired)?;
        verify_minisign_str(pubkey, &catalog_bytes, &minisig)?;
    } else if require_signature {
        return Err(RegistrySyncError::SignatureRequired);
    }

    let catalog_str = String::from_utf8(catalog_bytes)
        .map_err(|_| RegistrySyncError::ManifestParse("catalog.toml is not UTF-8".to_owned()))?;
    let catalog = parse_catalog_toml(&catalog_str)?;

    let mut listings = Vec::with_capacity(catalog.packs.len());
    for p in &catalog.packs {
        let local_rev = store_dir.and_then(|sdir| {
            let root = sdir.join(&p.id);
            read_active_rev(&root).ok().map(|r| r.rev)
        });
        let status = match (&local_rev, p.latest_rev.as_str()) {
            (None, _) => "not_installed",
            (Some(loc), lat)
                if !lat.is_empty() && (loc == lat || loc == &format!("{lat}-compacted")) =>
            {
                "up_to_date"
            }
            (Some(_), "") => "installed",
            (Some(_), _) => "update_available",
        };
        listings.push(RemotePackListing {
            pack_id: p.id.clone(),
            channel: p.channel.clone(),
            latest_rev: p.latest_rev.clone(),
            local_active_rev: local_rev,
            status,
            description: p.description.clone(),
        });
    }
    Ok((catalog, listings))
}

// ============================================================================
// Atomic Store Synchronizer & Fast Store Mounter
// ============================================================================

/// Options controlling `seark sync`.
#[derive(Clone, Debug, Default)]
pub struct SyncOptions {
    /// Specific pack IDs to sync; empty means sync all packs listed in `catalog.toml`.
    pub requested_packs: Vec<String>,
    /// Optional trusted Minisign/Ed25519 public key (`RWQ...` base64 or 64-char hex).
    pub trusted_pubkey: Option<String>,
    /// Reject unsigned catalogs even if `trusted_pubkey` was omitted.
    pub require_signature: bool,
    /// Automatically compact synced bundles into a fresh `base.srk` if the 15% threshold triggers.
    pub auto_compact: bool,
}

/// Outcome of syncing an individual pack into `store_dir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackSyncOutcome {
    pub pack_id: String,
    pub active_rev: String,
    pub catalog_epoch: u64,
    pub live_docs: u64,
    pub compacted: bool,
    pub was_already_up_to_date: bool,
}

/// Synchronizes packs from `source` into `store_dir` with Ed25519 signature verification,
/// `catalog_epoch` rollback rejection, BLAKE3 + CRC32C verification, and atomic `ACTIVE_REV` switch.
pub fn sync_registry_packs<S: RegistrySource>(
    source: &mut S,
    store_dir: &Path,
    opts: &SyncOptions,
) -> Result<Vec<PackSyncOutcome>, RegistrySyncError> {
    let catalog_bytes = source.fetch_catalog()?;
    if let Some(ref pubkey) = opts.trusted_pubkey {
        let minisig = source
            .fetch_catalog_minisig()?
            .ok_or(RegistrySyncError::SignatureRequired)?;
        verify_minisign_str(pubkey, &catalog_bytes, &minisig)?;
    } else if opts.require_signature {
        return Err(RegistrySyncError::SignatureRequired);
    }

    let catalog_str = String::from_utf8(catalog_bytes)
        .map_err(|_| RegistrySyncError::ManifestParse("catalog.toml is not UTF-8".to_owned()))?;
    let catalog = parse_catalog_toml(&catalog_str)?;

    let targets: Vec<&CatalogPackRef> = if opts.requested_packs.is_empty() {
        catalog.packs.iter().collect()
    } else {
        let mut selected = Vec::with_capacity(opts.requested_packs.len());
        for wanted in &opts.requested_packs {
            let found = catalog
                .packs
                .iter()
                .find(|p| &p.id == wanted)
                .ok_or_else(|| RegistrySyncError::PackNotInCatalog(wanted.clone()))?;
            selected.push(found);
        }
        selected
    };

    fs::create_dir_all(store_dir)?;
    let mut outcomes = Vec::with_capacity(targets.len());

    for pack_ref in targets {
        let manifest_toml = source.fetch_pack_manifest(&pack_ref.manifest)?;
        let manifest = parse_pack_manifest_toml(&manifest_toml)?;
        if manifest.pack_id != pack_ref.id {
            return Err(RegistrySyncError::ManifestParse(format!(
                "manifest pack_id '{}' does not match catalog entry '{}'",
                manifest.pack_id, pack_ref.id
            )));
        }

        let pack_root = store_dir.join(&manifest.pack_id);
        if pack_root.join(ACTIVE_REV_FILENAME).is_file() {
            let current = read_active_rev(&pack_root)?;
            if catalog.catalog_epoch < current.catalog_epoch {
                return Err(RegistrySyncError::CatalogEpochRollback {
                    pack_id: manifest.pack_id.clone(),
                    current: current.catalog_epoch,
                    incoming: catalog.catalog_epoch,
                });
            }
            if current.rev == manifest.hf_rev
                && current.base_blake3_hex == manifest.base_blake3
                && !opts.auto_compact
                && let Ok(mounted) = open_store_pack_fast(store_dir, &manifest.pack_id)
            {
                if catalog.catalog_epoch > current.catalog_epoch {
                    write_active_rev_atomic(
                        &pack_root,
                        &ActiveRevRecord {
                            rev: current.rev.clone(),
                            base_blake3_hex: current.base_blake3_hex,
                            catalog_epoch: catalog.catalog_epoch,
                        },
                    )?;
                }
                outcomes.push(PackSyncOutcome {
                    pack_id: manifest.pack_id,
                    active_rev: current.rev,
                    catalog_epoch: catalog.catalog_epoch,
                    live_docs: mounted.bundle.report().live_docs,
                    compacted: false,
                    was_already_up_to_date: true,
                });
                continue;
            }
        }

        // Fetch and cryptographically verify every artifact against manifest BLAKE3 digests.
        let mut base_bytes = source.fetch_artifact(&manifest, &manifest.base_file)?;
        verify_artifact_blake3(&manifest.base_file, &base_bytes, &manifest.base_blake3)?;

        let mut delta_blobs = Vec::with_capacity(manifest.deltas.len());
        for d in &manifest.deltas {
            let d_bytes = source.fetch_artifact(&manifest, &d.file)?;
            verify_artifact_blake3(&d.file, &d_bytes, &d.blake3)?;
            delta_blobs.push((d.gen_id, d_bytes));
        }

        let mut tb_blob = None;
        if let (Some(tf), Some(tb_expected)) =
            (&manifest.tombstones_file, &manifest.tombstones_blake3)
        {
            let tb_bytes = source.fetch_artifact(&manifest, tf)?;
            verify_artifact_blake3(tf, &tb_bytes, tb_expected)?;
            tb_blob = Some(tb_bytes);
        }

        let revs_dir = pack_root.join("revs");
        fs::create_dir_all(&revs_dir)?;
        let staging_dir = revs_dir.join(format!(
            "{}.staging_{}",
            manifest.hf_rev,
            std::process::id()
        ));
        if staging_dir.exists() {
            clear_readonly_tree(&staging_dir);
            let _ = fs::remove_dir_all(&staging_dir);
        }
        fs::create_dir_all(&staging_dir)?;

        let staged_base = staging_dir.join("base.srk");
        fs::write(&staged_base, &base_bytes)?;
        let mut staged_deltas = Vec::with_capacity(delta_blobs.len());
        for (gen_id, d_bytes) in &delta_blobs {
            let dp = staging_dir.join(format!("delta-{gen_id:04}.srk"));
            fs::write(&dp, d_bytes)?;
            staged_deltas.push(dp);
        }
        let staged_tb = if let Some(ref tb_bytes) = tb_blob {
            let tp = staging_dir.join("tombstones.bin");
            fs::write(&tp, tb_bytes)?;
            Some(tp)
        } else {
            None
        };

        // Full BLAKE3 footer + all-section CRC32C + P1/P2 verification before activation!
        let verified_bundle = VerifiedPackBundle::open_and_verify(
            &staged_base,
            &staged_deltas,
            staged_tb.as_deref(),
        )?;
        let mut live_docs = verified_bundle.report().live_docs;
        let mut final_base_b3 = manifest.base_blake3.clone();
        let mut final_rev = manifest.hf_rev.clone();
        let mut compacted = false;

        if opts.auto_compact && verified_bundle.report().compaction_needed {
            let base_view = SrkView::parse(&base_bytes).map_err(PackIoError::Srk)?;
            let mut delta_views = Vec::with_capacity(delta_blobs.len());
            for (_, db) in &delta_blobs {
                delta_views.push(SrkView::parse(db).map_err(PackIoError::Srk)?);
            }
            let tb_view = match tb_blob.as_deref() {
                Some(tb) => Some(TombstoneFileView::parse(tb).map_err(PackIoError::Tombstone)?),
                None => None,
            };
            let mount = PackMount::new(base_view, delta_views, tb_view)
                .map_err(|e| RegistrySyncError::CompactionFailed(e.to_string()))?;
            let comp = compact_pack_mount(&mount, &CompactionOptions::default())
                .map_err(|e| RegistrySyncError::CompactionFailed(e.to_string()))?;
            base_bytes = comp.srk_bytes;
            final_base_b3 = hex_encode_32(&blake3_hash(&base_bytes));
            final_rev = format!("{}-compacted", manifest.hf_rev);
            live_docs = u64::from(comp.stats.new_base_docs);
            compacted = true;

            // Replace staging directory contents with single compacted base.srk.
            drop(verified_bundle);
            for dp in &staged_deltas {
                let _ = fs::remove_file(dp);
            }
            if let Some(ref tp) = staged_tb {
                let _ = fs::remove_file(tp);
            }
            fs::write(&staged_base, &base_bytes)?;
            let _recheck = VerifiedPackBundle::open_and_verify(&staged_base, &[], None)?;
        } else {
            drop(verified_bundle);
        }

        // Harden committed `.srk` files read-only (`0444` / `FILE_ATTRIBUTE_READONLY`).
        let _ = set_file_readonly(&staged_base);
        if !compacted {
            for dp in &staged_deltas {
                let _ = set_file_readonly(dp);
            }
        }

        let final_rev_dir = revs_dir.join(&final_rev);
        if final_rev_dir.exists() {
            clear_readonly_tree(&final_rev_dir);
            fs::remove_dir_all(&final_rev_dir)?;
        }
        fs::rename(&staging_dir, &final_rev_dir)?;

        write_active_rev_atomic(
            &pack_root,
            &ActiveRevRecord {
                rev: final_rev.clone(),
                base_blake3_hex: final_base_b3,
                catalog_epoch: catalog.catalog_epoch,
            },
        )?;

        outcomes.push(PackSyncOutcome {
            pack_id: manifest.pack_id,
            active_rev: final_rev,
            catalog_epoch: catalog.catalog_epoch,
            live_docs,
            compacted,
            was_already_up_to_date: false,
        });
    }

    Ok(outcomes)
}

fn verify_artifact_blake3(
    artifact: &str,
    bytes: &[u8],
    expected_hex: &str,
) -> Result<(), RegistrySyncError> {
    let actual_hex = hex_encode_32(&blake3_hash(bytes));
    if actual_hex != expected_hex {
        return Err(RegistrySyncError::ArtifactBlake3Mismatch {
            artifact: artifact.to_owned(),
            expected: expected_hex.to_owned(),
            actual: actual_hex,
        });
    }
    Ok(())
}

/// Clears read-only permission bits recursively so staging/temp cleanup works on Windows & Unix.
pub fn clear_readonly_tree(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                clear_readonly_tree(&p);
            } else if let Ok(meta) = fs::metadata(&p) {
                let mut perms = meta.permissions();
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = fs::set_permissions(&p, perms);
            }
        }
    }
}

/// Mounted active revision of a pack inside `<store_dir>/<pack_id>`.
pub struct MountedStorePack {
    pub pack_id: String,
    pub active_rev: ActiveRevRecord,
    pub base_path: PathBuf,
    pub delta_paths: Vec<PathBuf>,
    pub tombstones_path: Option<PathBuf>,
    pub bundle: VerifiedPackBundle,
}

/// Cold-mounts `<store_dir>/<pack_id>` via its `ACTIVE_REV` pointer in `< 1 ms`.
pub fn open_store_pack_fast(
    store_dir: &Path,
    pack_id: &str,
) -> Result<MountedStorePack, RegistrySyncError> {
    validate_rev_slug(pack_id)?;
    let pack_root = store_dir.join(pack_id);
    let active_rev = read_active_rev(&pack_root)?;
    let rev_dir = pack_root.join("revs").join(&active_rev.rev);
    let base_path = rev_dir.join("base.srk");

    let mut delta_paths: Vec<PathBuf> = fs::read_dir(&rev_dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("delta-") && n.ends_with(".srk"))
        })
        .collect();
    delta_paths.sort();

    let tb_candidate = rev_dir.join("tombstones.bin");
    let tombstones_path = if tb_candidate.is_file() {
        Some(tb_candidate)
    } else {
        None
    };

    let bundle =
        VerifiedPackBundle::open_fast_mount(&base_path, &delta_paths, tombstones_path.as_deref())?;
    Ok(MountedStorePack {
        pack_id: pack_id.to_owned(),
        active_rev,
        base_path,
        delta_paths,
        tombstones_path,
        bundle,
    })
}

/// Discovers and fast-mounts all active packs in `store_dir` in deterministic sorted order.
pub fn list_store_packs_fast(store_dir: &Path) -> Result<Vec<MountedStorePack>, RegistrySyncError> {
    if !store_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut ids: Vec<String> = fs::read_dir(store_dir)?
        .filter_map(Result::ok)
        .filter(|e| e.path().join(ACTIVE_REV_FILENAME).is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    ids.sort();

    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        out.push(open_store_pack_fast(store_dir, &id)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seark_core::ed25519::{MinisignPublicKey, ed25519_public_key_from_seed, sign_minisign};
    use seark_core::hash::xxh3_64;
    use seark_core::rabitq::{encode_rabitq_doc, encode_sq4_doc};
    use seark_core::section_codec::{
        DocMetaInput, build_body_section, build_ident_section, build_metadata_section,
        build_sparse_section, encode_text_dense_f32, tokenize_sparse_terms,
    };
    use seark_core::srk_format::{DenseQuant, SectionKind, SrkFlags};
    use seark_core::srk_writer::{
        SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset,
    };
    use seark_core::tombstone::TombstoneFileBuilder;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p =
            std::env::temp_dir().join(format!("seark_reg_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn build_mini_srk(pack_id: &str, gen_id: u16, docs: &[(&str, &str)]) -> Vec<u8> {
        let dim = 64usize;
        let n = docs.len() as u32;
        let mut coarse = Vec::new();
        let mut fine = Vec::new();
        let mut sparse = Vec::new();
        let mut idents = Vec::new();
        let mut metas = Vec::new();
        let mut bodies = Vec::new();

        for &(url, body) in docs {
            let emb = encode_text_dense_f32(body, dim);
            coarse.extend_from_slice(&encode_rabitq_doc(&emb));
            fine.extend_from_slice(&encode_sq4_doc(&emb));
            sparse.push(tokenize_sparse_terms(body));
            idents.push(body);
            metas.push(DocMetaInput {
                url: url.to_owned(),
                anchor: String::new(),
                title: body.to_owned(),
                breadcrumb: "std".to_owned(),
                doc_type: "fn".to_owned(),
                updated_epoch_days: 20_500,
                scope_tag: pack_id.to_owned(),
            });
            bodies.push(body);
        }
        let (id_cnt, id_payload) = build_ident_section(&idents);
        let mut flag_bits =
            SrkFlags::UNIT_NORM_DENSE | SrkFlags::HAS_FINE_DENSE | SrkFlags::HAS_BODY_CHUNKS;
        if gen_id > 0 {
            flag_bits |= SrkFlags::IS_DELTA;
        }
        SrkBuilder::build_pack(
            &SrkPackMeta {
                flags: SrkFlags::from_bits(flag_bits).unwrap(),
                num_docs: n,
                dense_dim: dim as u16,
                dense_quant: DenseQuant::RaBitQ,
                model_id_hash: xxh3_64(b"m"),
                generation_id: gen_id,
                pack_id_hash: xxh3_64(pack_id.as_bytes()),
            },
            vec![
                SrkSectionInput {
                    kind: SectionKind::TombstoneBitset,
                    flags: 0,
                    elem_count: u64::from(n),
                    payload: encode_tombstone_bitset(n, &[]).unwrap(),
                },
                SrkSectionInput {
                    kind: SectionKind::DenseCoarse,
                    flags: 0,
                    elem_count: u64::from(n),
                    payload: coarse,
                },
                SrkSectionInput {
                    kind: SectionKind::DenseFine,
                    flags: 0,
                    elem_count: u64::from(n),
                    payload: fine,
                },
                SrkSectionInput {
                    kind: SectionKind::SparseInverted,
                    flags: 0,
                    elem_count: u64::from(n),
                    payload: build_sparse_section(&sparse),
                },
                SrkSectionInput {
                    kind: SectionKind::IdentifierInverted,
                    flags: 0,
                    elem_count: id_cnt,
                    payload: id_payload,
                },
                SrkSectionInput {
                    kind: SectionKind::CompactMetadata,
                    flags: 0,
                    elem_count: u64::from(n),
                    payload: build_metadata_section(&metas),
                },
                SrkSectionInput {
                    kind: SectionKind::BodyChunks,
                    flags: 0,
                    elem_count: u64::from(n),
                    payload: build_body_section(&bodies),
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn signed_registry_sync_epoch_rollback_and_auto_compaction() {
        let root = temp_dir("sync");
        let reg_dir = root.join("registry");
        let store_dir = root.join("store");
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let blob_dir = reg_dir.join("blobs").join("rust-std").join(rev);
        fs::create_dir_all(&blob_dir).unwrap();
        fs::create_dir_all(reg_dir.join("packs")).unwrap();

        let base_bytes = build_mini_srk(
            "rust-std",
            0,
            &[
                ("https://doc.rust-lang.org/std/vec.html", "std::vec::Vec v1"),
                ("https://doc.rust-lang.org/std/old.html", "std::old removed"),
            ],
        );
        let delta_bytes = build_mini_srk(
            "rust-std",
            1,
            &[("https://doc.rust-lang.org/std/pin.html", "std::pin::Pin")],
        );
        let mut tb_b = TombstoneFileBuilder::new(xxh3_64(b"rust-std"), 1);
        tb_b.add_generation(0, 2, &[1]).unwrap();
        tb_b.add_generation(1, 1, &[]).unwrap();
        let tb_bytes = tb_b.build().unwrap();

        let base_b3 = hex_encode_32(&blake3_hash(&base_bytes));
        let delta_b3 = hex_encode_32(&blake3_hash(&delta_bytes));
        let tb_b3 = hex_encode_32(&blake3_hash(&tb_bytes));

        fs::write(blob_dir.join("base.srk"), &base_bytes).unwrap();
        fs::write(blob_dir.join("delta-0001.srk"), &delta_bytes).unwrap();
        fs::write(blob_dir.join("tombstones.bin"), &tb_bytes).unwrap();

        let pack_manifest = format!(
            "pack_id = \"rust-std\"\n\
             hf_rev = \"{rev}\"\n\
             source_license = \"MIT OR Apache-2.0\"\n\
             mode = \"full_text\"\n\
             base_file = \"base.srk\"\n\
             base_blake3 = \"{base_b3}\"\n\
             tombstones_file = \"tombstones.bin\"\n\
             tombstones_blake3 = \"{tb_b3}\"\n\
             scope_tags = [\"rust-std\"]\n\
             ecosystem_bindings = [\"cargo:std\"]\n\
             \n\
             [[deltas]]\n\
             gen_id = 1\n\
             file = \"delta-0001.srk\"\n\
             blake3 = \"{delta_b3}\"\n"
        );
        fs::write(reg_dir.join("packs/rust-std.toml"), pack_manifest).unwrap();

        let catalog_v10 = format!(
            "catalog_epoch = 10\n\
             registry_name = \"seark-official\"\n\
             \n\
             [[packs]]\n\
             id = \"rust-std\"\n\
             manifest = \"packs/rust-std.toml\"\n\
             latest_rev = \"{rev}\"\n\
             channel = \"stable\"\n"
        );
        let seed = [0x11u8; 32];
        let key_id = *b"REGKEY01";
        let pk = MinisignPublicKey {
            key_id: Some(key_id),
            public_key: ed25519_public_key_from_seed(&seed),
        };
        let pk_b64 = pk.to_minisign_base64();
        let minisig_v10 = sign_minisign(&seed, key_id, catalog_v10.as_bytes(), "epoch=10");
        fs::write(reg_dir.join("catalog.toml"), &catalog_v10).unwrap();
        fs::write(reg_dir.join("catalog.toml.minisig"), &minisig_v10).unwrap();

        // 1. Sync without auto-compact first, verifying signature + delta + tombstones.
        let mut src = LocalDirRegistrySource::new(&reg_dir);
        let outcomes = sync_registry_packs(
            &mut src,
            &store_dir,
            &SyncOptions {
                requested_packs: vec!["rust-std".to_owned()],
                trusted_pubkey: Some(pk_b64.clone()),
                require_signature: true,
                auto_compact: false,
            },
        )
        .unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].live_docs, 2);
        assert!(!outcomes[0].compacted);

        let mounted = list_store_packs_fast(&store_dir).unwrap();
        assert_eq!(mounted.len(), 1);
        assert_eq!(mounted[0].delta_paths.len(), 1);
        assert!(mounted[0].bundle.report().compaction_needed);

        // 2. Rollback attack to catalog_epoch = 9 (even validly signed!) MUST be rejected!
        let catalog_v9 = catalog_v10.replace("catalog_epoch = 10", "catalog_epoch = 9");
        let minisig_v9 = sign_minisign(&seed, key_id, catalog_v9.as_bytes(), "epoch=9");
        fs::write(reg_dir.join("catalog.toml"), &catalog_v9).unwrap();
        fs::write(reg_dir.join("catalog.toml.minisig"), &minisig_v9).unwrap();

        let err = sync_registry_packs(
            &mut src,
            &store_dir,
            &SyncOptions {
                requested_packs: vec!["rust-std".to_owned()],
                trusted_pubkey: Some(pk_b64.clone()),
                require_signature: true,
                auto_compact: false,
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            RegistrySyncError::CatalogEpochRollback {
                current: 10,
                incoming: 9,
                ..
            }
        ));

        // 3. Epoch 11 with auto_compact = true compacts into a single base.srk!
        let catalog_v11 = catalog_v10.replace("catalog_epoch = 10", "catalog_epoch = 11");
        let minisig_v11 = sign_minisign(&seed, key_id, catalog_v11.as_bytes(), "epoch=11");
        fs::write(reg_dir.join("catalog.toml"), &catalog_v11).unwrap();
        fs::write(reg_dir.join("catalog.toml.minisig"), &minisig_v11).unwrap();

        let outcomes2 = sync_registry_packs(
            &mut src,
            &store_dir,
            &SyncOptions {
                requested_packs: vec!["rust-std".to_owned()],
                trusted_pubkey: Some(pk_b64),
                require_signature: true,
                auto_compact: true,
            },
        )
        .unwrap();
        assert!(outcomes2[0].compacted);
        assert_eq!(outcomes2[0].live_docs, 2);

        let mounted_after = open_store_pack_fast(&store_dir, "rust-std").unwrap();
        assert_eq!(mounted_after.delta_paths.len(), 0);
        assert!(!mounted_after.bundle.report().compaction_needed);

        clear_readonly_tree(&root);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn huggingface_manifest_validation_and_remote_listing() {
        let valid_sha = "349853ee1958784c1ed317e9224fbd44afa6a14c";
        let b3 = "712e73b4b33aa60d1392596c764b3885f97a8da1ab484e97536450c5c5cc118b";
        let raw = format!(
            "pack_id = \"rust-std\"\n\
             hf_repo = \"mikan-919/seark-packs\"\n\
             hf_prefix = \"rust-std\"\n\
             hf_rev = \"{valid_sha}\"\n\
             mode = \"full_text\"\n\
             base_file = \"base.srk\"\n\
             base_blake3 = \"{b3}\"\n"
        );
        let parsed = parse_pack_manifest_toml(&raw).unwrap();
        assert_eq!(parsed.hf_repo.as_deref(), Some("mikan-919/seark-packs"));
        assert_eq!(
            resolve_hf_artifact_url(
                DEFAULT_HF_ENDPOINT,
                "mikan-919/seark-packs",
                &parsed.hf_rev,
                parsed.hf_prefix.as_deref(),
                &parsed.pack_id,
                &parsed.base_file,
            ),
            format!(
                "https://huggingface.co/datasets/mikan-919/seark-packs/resolve/{valid_sha}/rust-std/base.srk"
            )
        );

        // Non-40-char branch name with hf_repo MUST be rejected!
        let bad_branch = raw.replace(valid_sha, "main");
        assert!(parse_pack_manifest_toml(&bad_branch).is_err());

        // Path traversal in hf_repo MUST be rejected!
        let bad_repo = raw.replace("mikan-919/seark-packs", "mikan-919/../evil");
        assert!(parse_pack_manifest_toml(&bad_repo).is_err());
    }
}
