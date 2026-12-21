// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dual-transport (`--stdio` & `--http 127.0.0.1:29484`) zero-dependency MCP
//! server enforcing P2 (`OverlayTombstones::admit`) and P6 (`SessionApprovedUrl`)
//! proof witnesses (`#![forbid(unsafe_code)]`, `std`-only).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use seark_core::budget::{
    BudgetPackConfig, DEFAULT_SESSION_SEEN_DOCS_CAPACITY, SessionSeenDocs, estimate_tokens,
    pack_search_hits, truncate_to_token_budget,
};
use seark_core::hash::xxh3_64;
use seark_core::l0_memory::{
    DEFAULT_PROMOTE_MIN_HITS, L0_MEMORY_GEN_ID, L0MemoryStore, MemoryEntryInput,
    MemoryPromoteOptions, is_l0_memory_hit, merge_l0_and_l1_responses,
};
use seark_core::l1_engine::{
    PackMount, RankerMode, SearchKernels, SearchParams, SearchResponse, SearchTimings,
    search_packs_with_ranker,
};
use seark_core::l2_aggregator::{L2Mode, L2TimeRange, is_l2_web_hit, merge_local_and_l2_responses};
use seark_core::mcp_session::{
    DEFAULT_SESSION_ALLOWLIST_CAPACITY, SessionAllowlist, SessionApprovedUrl, canonicalize_http_url,
};
use seark_core::section_codec::{
    DecodedDocMeta, MetaSectionView, canonicalize_url_key_hash, decode_body_chunk,
};
use seark_core::srk_format::{SectionKind, SrkView};
use seark_core::tombstone::{DocRef, TombstoneFileView};
use seark_core::worktree_lsm::{WORKTREE_DEFAULT_DENSE_DIM, is_workspace_code_url};
use seark_io::fetcher::{FetchOptions, GroundingFetcher};
use seark_io::l2_providers::{
    L2JsonExecutor, L2RuntimeConfig, UNTRUSTED_EXTERNAL_WEB_TRUST_LEVEL,
    cache_l2_hits_into_l0_memory, execute_l2_meta_search, parse_provider_csv,
};
use seark_io::memory_store::{
    DiskPromoteConfig, current_epoch_secs, promote_l0_to_standalone_srk, promote_l0_to_store_pack,
    save_memory_store_atomic,
};
use seark_io::workspace_hints::WorkspaceHints;
use seark_io::worktree_sync::{
    WorktreeSyncOptions, WorktreeSyncReport, open_worktree_pack_fast, sync_worktree_pack,
};
use seark_io::{BundleVerifyReport, VerifiedPackBundle};

use crate::json_rpc::{
    JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS, JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR, JsonRpcId, JsonRpcRequest, JsonValue,
    decode_jsonrpc_request, jsonrpc_err, jsonrpc_ok, parse_json,
};

const MAX_HTTP_SESSIONS: usize = 64;
const MAX_MCP_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_KEEPALIVE_REQUESTS_PER_CONN: usize = 100;
const STDIO_SESSION_KEY: &str = "stdio-local";

/// External page returned by an [`McpPageFetcher`].
#[derive(Clone, Debug)]
pub struct ExternalFetchedPage {
    pub final_url: String,
    pub title: String,
    pub content_type: String,
    pub extracted_text: String,
    pub trust_level: &'static str,
}

/// Bridge for fetching external pages strictly gated by a P6 [`SessionApprovedUrl`] witness.
pub trait McpPageFetcher {
    fn fetch_session_url(
        &mut self,
        approved: &SessionApprovedUrl,
        anchor: Option<&str>,
        max_chars: usize,
    ) -> Result<ExternalFetchedPage, String>;
}

/// Offline-only fetcher (`--offline` mode & offline unit tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopOfflineFetcher;

impl McpPageFetcher for NoopOfflineFetcher {
    fn fetch_session_url(
        &mut self,
        _approved: &SessionApprovedUrl,
        _anchor: Option<&str>,
        _max_chars: usize,
    ) -> Result<ExternalFetchedPage, String> {
        Err("live network fetch is disabled in --offline mode".to_owned())
    }
}

/// Production P5 SSRF-guarded fetcher backed by [`seark_io::fetcher::GroundingFetcher`].
#[derive(Default)]
pub struct LiveGroundingFetcher(pub GroundingFetcher);

impl McpPageFetcher for LiveGroundingFetcher {
    fn fetch_session_url(
        &mut self,
        approved: &SessionApprovedUrl,
        anchor: Option<&str>,
        max_chars: usize,
    ) -> Result<ExternalFetchedPage, String> {
        let opts = FetchOptions {
            anchor: anchor.filter(|s| !s.is_empty()).map(ToOwned::to_owned),
            max_chars,
            ..FetchOptions::default()
        };
        let doc = self
            .0
            .fetch_approved(approved, &opts)
            .map_err(|e| e.to_string())?;
        Ok(ExternalFetchedPage {
            final_url: doc.final_url,
            title: doc.title,
            content_type: doc.content_type,
            extracted_text: doc.extracted_text,
            trust_level: doc.trust_level,
        })
    }
}

/// Mounted `.srk` bundle metadata and view exposed to the MCP engine.
pub struct MountedPackDescriptor<'a> {
    pub label: String,
    pub active_rev: Option<String>,
    pub report: BundleVerifyReport,
    pub mount: PackMount<'a>,
}

/// Runtime configuration for [`McpEngine`].
#[derive(Clone)]
pub struct McpServerConfig {
    pub allowlist_capacity: usize,
    pub default_top_k: usize,
    pub default_max_per_url: usize,
    pub now_epoch_days: u16,
    pub now_epoch_secs_override: Option<u64>,
    pub workspace_hints: Option<WorkspaceHints>,
    pub memory_enabled: bool,
    pub memory_path: Option<PathBuf>,
    pub store_dir: Option<PathBuf>,
    pub initial_memory: Option<L0MemoryStore>,
    pub workspace_code_dir: Option<PathBuf>,
    pub workspace_auto_sync: bool,
    pub workspace_dense_dim: u16,
    pub workspace_debounce_ms: u64,
    pub l2_mode: L2Mode,
    pub l2_config: L2RuntimeConfig,
    pub l2_offline_airgap: bool,
    pub l2_executor: Option<Arc<dyn L2JsonExecutor>>,
}

impl fmt::Debug for McpServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpServerConfig")
            .field("allowlist_capacity", &self.allowlist_capacity)
            .field("default_top_k", &self.default_top_k)
            .field("default_max_per_url", &self.default_max_per_url)
            .field("now_epoch_days", &self.now_epoch_days)
            .field("memory_enabled", &self.memory_enabled)
            .field("workspace_code_dir", &self.workspace_code_dir)
            .field("l2_mode", &self.l2_mode)
            .field("l2_offline_airgap", &self.l2_offline_airgap)
            .field("has_l2_executor", &self.l2_executor.is_some())
            .finish()
    }
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            allowlist_capacity: DEFAULT_SESSION_ALLOWLIST_CAPACITY,
            default_top_k: 5,
            default_max_per_url: 2,
            now_epoch_days: 20_500,
            now_epoch_secs_override: None,
            workspace_hints: None,
            memory_enabled: true,
            memory_path: None,
            store_dir: None,
            initial_memory: None,
            workspace_code_dir: None,
            workspace_auto_sync: true,
            workspace_dense_dim: WORKTREE_DEFAULT_DENSE_DIM,
            workspace_debounce_ms: 250,
            l2_mode: L2Mode::Off,
            l2_config: L2RuntimeConfig::default(),
            l2_offline_airgap: false,
            l2_executor: None,
        }
    }
}

struct OwnedWorktreePack {
    pack_id: String,
    active_rev: String,
    bundle: VerifiedPackBundle,
}

struct McpSessionState {
    allowlist: SessionAllowlist,
    seen_docs: SessionSeenDocs,
    approved_workspace_urls: BTreeSet<String>,
    workspace_url_order: VecDeque<String>,
}

impl McpSessionState {
    fn register_workspace_url(&mut self, raw_url: &str, capacity: usize) -> bool {
        if !is_workspace_code_url(raw_url) {
            return false;
        }
        let base = raw_url.split('#').next().unwrap_or(raw_url).trim();
        if base.is_empty() {
            return false;
        }
        if self.approved_workspace_urls.contains(base) {
            return true;
        }
        let cap = capacity.max(1);
        while self.approved_workspace_urls.len() >= cap {
            if let Some(oldest) = self.workspace_url_order.pop_front() {
                self.approved_workspace_urls.remove(&oldest);
            } else {
                break;
            }
        }
        self.approved_workspace_urls.insert(base.to_owned());
        self.workspace_url_order.push_back(base.to_owned());
        true
    }

    fn is_workspace_url_approved(&self, raw_url: &str) -> bool {
        let base = raw_url.split('#').next().unwrap_or(raw_url).trim();
        self.approved_workspace_urls.contains(base)
    }
}

/// Stateful MCP request processor maintaining bounded per-session P6 URL allowlists,
/// P7 seen-chunk delta deduplication state, verified L0 working memory (`.smem`),
/// and hot-reloadable Tier-1 Live Git Worktree LSM packs (`.swst` + `base/delta .srk`).
pub struct McpEngine<'a, F: McpPageFetcher> {
    packs: &'a [MountedPackDescriptor<'a>],
    mount_slice: Vec<PackMount<'a>>,
    worktree_pack: Option<OwnedWorktreePack>,
    last_worktree_sync: Option<Instant>,
    l0_memory: L0MemoryStore,
    kernels: SearchKernels<'a>,
    config: McpServerConfig,
    fetcher: F,
    sessions: BTreeMap<String, McpSessionState>,
    session_order: VecDeque<String>,
    next_session_nonce: u64,
}

impl<'a, F: McpPageFetcher> McpEngine<'a, F> {
    #[must_use]
    pub fn new(
        packs: &'a [MountedPackDescriptor<'a>],
        kernels: SearchKernels<'a>,
        mut config: McpServerConfig,
        fetcher: F,
    ) -> Self {
        let mount_slice = packs.iter().map(|d| d.mount.clone()).collect();
        let l0_memory = config
            .initial_memory
            .take()
            .unwrap_or_else(|| L0MemoryStore::new("mcp-default"));
        let initial_worktree =
            match (&config.workspace_code_dir, &config.store_dir) {
                (Some(ws_dir), Some(s_dir)) => open_worktree_pack_fast(ws_dir, s_dir, None)
                    .ok()
                    .map(|m| OwnedWorktreePack {
                        pack_id: m.pack_id,
                        active_rev: m.active_rev.rev,
                        bundle: m.bundle,
                    }),
                _ => None,
            };
        Self {
            packs,
            mount_slice,
            worktree_pack: initial_worktree,
            last_worktree_sync: None,
            l0_memory,
            kernels,
            config,
            fetcher,
            sessions: BTreeMap::new(),
            session_order: VecDeque::new(),
            next_session_nonce: 1,
        }
    }

    /// Runs incremental worktree LSM sync and hot-reloads `self.worktree_pack` if `ACTIVE_REV` advanced.
    pub fn refresh_worktree_pack(
        &mut self,
        force_rebuild: bool,
        force_compact: bool,
        force_hash_check: bool,
    ) -> Result<WorktreeSyncReport, String> {
        let ws_dir = self.config.workspace_code_dir.as_ref().ok_or_else(|| {
            "live workspace code indexing is not enabled (launch with 'seark mcp --workspace-code')"
                .to_owned()
        })?;
        let store_dir = self.config.store_dir.as_ref().ok_or_else(|| {
            "store_dir is not configured on McpServerConfig for workspace code sync".to_owned()
        })?;
        let opts = WorktreeSyncOptions {
            dense_dim: self.config.workspace_dense_dim,
            force_rebuild,
            force_compact,
            force_hash_check,
            auto_compact: true,
            ..WorktreeSyncOptions::default()
        };
        let rep = sync_worktree_pack(ws_dir, store_dir, &opts).map_err(|e| e.to_string())?;
        let need_remount = self
            .worktree_pack
            .as_ref()
            .is_none_or(|cur| cur.active_rev != rep.active_rev);
        if need_remount {
            let mounted = open_worktree_pack_fast(ws_dir, store_dir, None)
                .map_err(|e| format!("failed to hot-mount refreshed worktree pack: {e}"))?;
            self.worktree_pack = Some(OwnedWorktreePack {
                pack_id: mounted.pack_id,
                active_rev: mounted.active_rev.rev,
                bundle: mounted.bundle,
            });
        }
        self.last_worktree_sync = Some(Instant::now());
        Ok(rep)
    }

    fn auto_refresh_worktree_if_due(&mut self) -> Result<(), String> {
        if self.config.workspace_code_dir.is_none()
            || self.config.store_dir.is_none()
            || !self.config.workspace_auto_sync
        {
            return Ok(());
        }
        let debounce = Duration::from_millis(self.config.workspace_debounce_ms);
        let due = self.worktree_pack.is_none()
            || self
                .last_worktree_sync
                .is_none_or(|last| last.elapsed() >= debounce);
        if due {
            let _ = self.refresh_worktree_pack(false, false, false)?;
        }
        Ok(())
    }

    fn effective_now_secs(&self) -> u64 {
        self.config
            .now_epoch_secs_override
            .unwrap_or_else(current_epoch_secs)
    }

    fn persist_memory_if_configured(&self) -> Result<bool, String> {
        if let Some(ref path) = self.config.memory_path {
            save_memory_store_atomic(path, &self.l0_memory)
                .map_err(|e| format!("failed to persist L0 .smem '{}': {e}", path.display()))?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn mint_http_session_id(&mut self) -> String {
        let n = self.next_session_nonce;
        self.next_session_nonce = self.next_session_nonce.wrapping_add(1);
        let h = xxh3_64(&n.to_le_bytes());
        format!("seark-sess-{n:04x}-{h:016x}")
    }

    fn session_state_mut(&mut self, session_key: &str) -> &mut McpSessionState {
        if !self.sessions.contains_key(session_key) {
            while self.sessions.len() >= MAX_HTTP_SESSIONS {
                if let Some(oldest) = self.session_order.pop_front() {
                    if oldest != STDIO_SESSION_KEY {
                        self.sessions.remove(&oldest);
                    } else {
                        self.session_order.push_back(oldest);
                        break;
                    }
                } else {
                    break;
                }
            }
            let sid = xxh3_64(session_key.as_bytes());
            self.sessions.insert(
                session_key.to_owned(),
                McpSessionState {
                    allowlist: SessionAllowlist::new(sid, self.config.allowlist_capacity),
                    seen_docs: SessionSeenDocs::new(DEFAULT_SESSION_SEEN_DOCS_CAPACITY),
                    approved_workspace_urls: BTreeSet::new(),
                    workspace_url_order: VecDeque::new(),
                },
            );
            self.session_order.push_back(session_key.to_owned());
        }
        self.sessions
            .get_mut(session_key)
            .expect("inserted session")
    }

    /// Processes a raw JSON-RPC 2.0 UTF-8 payload for `session_key`.
    /// Returns `None` for valid JSON-RPC Notifications (messages without `"id"`).
    pub fn handle_raw_json(&mut self, session_key: &str, raw_json: &str) -> Option<JsonValue> {
        let val = match parse_json(raw_json) {
            Ok(v) => v,
            Err(e) => {
                return Some(jsonrpc_err(
                    &JsonRpcId::Null,
                    JSONRPC_PARSE_ERROR,
                    &e.to_string(),
                    None,
                ));
            }
        };

        let req = match decode_jsonrpc_request(&val) {
            Ok(r) => r,
            Err((id_opt, msg)) => {
                let id = id_opt.unwrap_or(JsonRpcId::Null);
                return Some(jsonrpc_err(&id, JSONRPC_INVALID_REQUEST, &msg, None));
            }
        };

        self.dispatch_request(session_key, req)
    }

    fn dispatch_request(&mut self, session_key: &str, req: JsonRpcRequest) -> Option<JsonValue> {
        let Some(ref id) = req.id else {
            // JSON-RPC 2.0 notification (`notifications/initialized`, `notifications/cancelled`, etc.)
            return None;
        };

        match req.method.as_str() {
            "initialize" => Some(jsonrpc_ok(id, self.handle_initialize(&req.params))),
            "ping" => Some(jsonrpc_ok(id, JsonValue::Object(BTreeMap::new()))),
            "tools/list" => Some(jsonrpc_ok(id, self.handle_tools_list())),
            "tools/call" => Some(self.handle_tools_call(session_key, id, &req.params)),
            _ => Some(jsonrpc_err(
                id,
                JSONRPC_METHOD_NOT_FOUND,
                &format!("unknown MCP method '{}'", req.method),
                None,
            )),
        }
    }

    fn handle_initialize(&mut self, params: &JsonValue) -> JsonValue {
        let requested_ver = params
            .get("protocolVersion")
            .and_then(JsonValue::as_str)
            .unwrap_or("2024-11-05");
        let negotiated = match requested_ver {
            "2025-03-26" => "2025-03-26",
            _ => "2024-11-05",
        };
        JsonValue::obj([
            ("protocolVersion", JsonValue::Str(negotiated.to_owned())),
            (
                "capabilities",
                JsonValue::obj([(
                    "tools",
                    JsonValue::obj([("listChanged", JsonValue::Bool(false))]),
                )]),
            ),
            (
                "serverInfo",
                JsonValue::obj([
                    ("name", JsonValue::Str("seark".to_owned())),
                    (
                        "version",
                        JsonValue::Str(env!("CARGO_PKG_VERSION").to_owned()),
                    ),
                ]),
            ),
        ])
    }

    fn handle_tools_list(&self) -> JsonValue {
        let tools = vec![
            tool_schema(
                "seark_search",
                "Local-first L1 hybrid search (Dense RaBitQ/SQ4 + Sparse BMW + Identifier exact/suffix + Katakana<->ASCII consonant-skeleton cross-script matching) over verified .srk packs. Supports strict P7 token budgets, 0-token low-confidence passthrough, and per-session KV delta deduplication.",
                JsonValue::obj([
                    (
                        "query",
                        prop_schema(
                            "string",
                            "Search query (identifiers, error codes, English, or Japanese Katakana/mixed prose)",
                        ),
                    ),
                    (
                        "top_k",
                        prop_schema("integer", "Maximum results to return (1..=50, default 5)"),
                    ),
                    (
                        "max_per_url",
                        prop_schema("integer", "Maximum chunks per canonical URL (default 2)"),
                    ),
                    (
                        "scope",
                        prop_schema("string", "Optional hard scope_tag filter"),
                    ),
                    (
                        "prefer_scope",
                        prop_schema("string", "Optional soft-boosted scope_tag"),
                    ),
                    (
                        "budget_tokens",
                        prop_schema(
                            "integer",
                            "Optional strict upper bound on packed_context & snippet tokens (P7 verified)",
                        ),
                    ),
                    (
                        "passthrough",
                        prop_schema(
                            "boolean",
                            "If true, emit 0 tokens and empty hits when L1 confidence falls below threshold",
                        ),
                    ),
                    (
                        "min_score_q16",
                        prop_schema("integer", "Optional Q0.16 score floor (0..=65536)"),
                    ),
                    (
                        "dedup_session",
                        prop_schema(
                            "boolean",
                            "If true, omit redundant body text for chunks already delivered in this MCP session",
                        ),
                    ),
                    (
                        "ranker",
                        prop_schema(
                            "string",
                            "Optional L1 ranker mode: 'hybrid' (default 2-stage Impact-BM25F+ + Identifier + lazy SQ4/RaBitQ) or 'bm25' (pure zero-copy Impact-BM25F/BM25+)",
                        ),
                    ),
                    (
                        "l2_mode",
                        prop_schema(
                            "string",
                            "Optional L2 external JSON search policy ('off' [default], 'auto' [fallback when L0/L1 confidence is low or stale], or 'always')",
                        ),
                    ),
                    (
                        "l2_providers",
                        prop_schema(
                            "string",
                            "Optional comma-separated L2 JSON provider IDs (e.g. 'wikipedia,crates-io,hn-algolia,github-repos,brave,tavily')",
                        ),
                    ),
                    (
                        "time_range",
                        prop_schema(
                            "string",
                            "Optional recency window ('any' [default], 'day', 'week', 'month', 'year')",
                        ),
                    ),
                    (
                        "l2_cache_memory",
                        prop_schema(
                            "boolean",
                            "If true, caches retrieved L2 external JSON findings into verified L0 working memory (.smem, 3-day TTL)",
                        ),
                    ),
                ]),
                &["query"],
            ),
            tool_schema(
                "seark_read_chunk",
                "Reads a grounded chunk offline from a local full_text .srk pack by (pack_id_hash, gen_id, local_doc_id) or URL, enforcing P2 tombstone exclusion and optional token budgets.",
                JsonValue::obj([
                    (
                        "pack_id_hash",
                        prop_schema("string", "16-char hex pack_id_hash from search hit"),
                    ),
                    ("gen_id", prop_schema("integer", "Generation ID (u16)")),
                    (
                        "local_doc_id",
                        prop_schema("integer", "Local document ID within generation (u32)"),
                    ),
                    (
                        "url",
                        prop_schema(
                            "string",
                            "Alternative lookup by canonical URL (with optional #anchor)",
                        ),
                    ),
                    (
                        "max_chars",
                        prop_schema(
                            "integer",
                            "Maximum body characters to return (default 4000)",
                        ),
                    ),
                    (
                        "budget_tokens",
                        prop_schema(
                            "integer",
                            "Optional strict token budget cap on returned body text",
                        ),
                    ),
                ]),
                &[],
            ),
            tool_schema(
                "seark_read_page",
                "Reads full grounded page or anchor section for a URL previously returned by seark_search in this session (enforces P6 SessionApprovedUrl witness + offline full_text .srk priority + P5 SSRF-guarded live fetch fallback + optional P7 token budget).",
                JsonValue::obj([
                    (
                        "url",
                        prop_schema(
                            "string",
                            "HTTP(S) URL previously returned by seark_search in this session",
                        ),
                    ),
                    (
                        "anchor",
                        prop_schema("string", "Optional section/method anchor ID"),
                    ),
                    (
                        "max_chars",
                        prop_schema("integer", "Maximum characters to extract (default 4000)"),
                    ),
                    (
                        "budget_tokens",
                        prop_schema(
                            "integer",
                            "Optional strict token budget cap on returned page content",
                        ),
                    ),
                    (
                        "prefer_offline",
                        prop_schema(
                            "boolean",
                            "Serve from mounted full_text .srk pack first if available (default true)",
                        ),
                    ),
                ]),
                &["url"],
            ),
            tool_schema(
                "seark_pack_status",
                "Returns mounted .srk pack inventory, L0 working-memory stats, active revisions, live/deleted document counts, 15% compaction flags, session allowlist size, and workspace hints.",
                JsonValue::Object(BTreeMap::new()),
                &[],
            ),
            tool_schema(
                "seark_memory_save",
                "Autonomously saves or reinforces (upserts) an engineering finding, root cause, API invariant, or codebase note in verified L0 working memory (.smem, P8 TTL-governed). Immediately searchable via seark_search across English and Japanese Katakana.",
                JsonValue::obj([
                    (
                        "title",
                        prop_schema("string", "Concise summary title or symbol path"),
                    ),
                    (
                        "body",
                        prop_schema(
                            "string",
                            "Detailed verified finding, code invariant, or usage note",
                        ),
                    ),
                    (
                        "key",
                        prop_schema(
                            "string",
                            "Optional canonical URL (https://...) or code symbol (crate::mod::fn) for deterministic upsert",
                        ),
                    ),
                    (
                        "anchor",
                        prop_schema("string", "Optional URL fragment / anchor without '#'"),
                    ),
                    (
                        "scope",
                        prop_schema(
                            "string",
                            "Optional scope_tag facet (e.g. 'seark', 'rust-std')",
                        ),
                    ),
                    (
                        "doc_type",
                        prop_schema(
                            "string",
                            "Optional entry classification (default 'finding')",
                        ),
                    ),
                    (
                        "ttl_secs",
                        prop_schema(
                            "integer",
                            "Optional TTL in seconds for unpinned entries (default 1209600 = 14d)",
                        ),
                    ),
                    (
                        "pinned",
                        prop_schema(
                            "boolean",
                            "If true, exempts entry from TTL expiry and marks it immediately eligible for .srk promotion",
                        ),
                    ),
                ]),
                &["title", "body"],
            ),
            tool_schema(
                "seark_memory_delete",
                "Deletes an obsolete or refuted L0 working-memory entry by key/URL or mem_key_hash, optionally running physical GC compaction.",
                JsonValue::obj([
                    (
                        "key",
                        prop_schema("string", "Optional key, symbol, or URL to delete"),
                    ),
                    (
                        "anchor",
                        prop_schema("string", "Optional anchor associated with key"),
                    ),
                    (
                        "mem_key_hash",
                        prop_schema("string", "Optional 16-char hex mem_key_hash"),
                    ),
                    (
                        "gc",
                        prop_schema(
                            "boolean",
                            "If true, physically purges deleted and expired non-pinned slots",
                        ),
                    ),
                ]),
                &[],
            ),
            tool_schema(
                "seark_memory_status",
                "Inspects L0 working-memory (.smem) statistics, TTL decay health, reinforcement counts, and top active findings.",
                JsonValue::obj([
                    (
                        "include_entries",
                        prop_schema("boolean", "Include active entry summaries (default true)"),
                    ),
                    (
                        "limit",
                        prop_schema("integer", "Maximum entries to list (1..=100, default 20)"),
                    ),
                ]),
                &[],
            ),
            tool_schema(
                "seark_memory_promote",
                "Promotes high-value L0 working-memory entries (pinned or hit_count >= min_hits) into a verified .srk v1 pack or appends a delta-NNNN.srk + tombstones.bin revision to an active store pack.",
                JsonValue::obj([
                    (
                        "to_pack",
                        prop_schema(
                            "string",
                            "Target pack_id in local store (creates base.srk or appends delta-NNNN.srk + upsert tombstones)",
                        ),
                    ),
                    (
                        "out_srk",
                        prop_schema("string", "Alternative standalone output .srk file path"),
                    ),
                    (
                        "min_hits",
                        prop_schema(
                            "integer",
                            "Minimum reinforcement hit_count for unpinned entries (default 2)",
                        ),
                    ),
                    (
                        "include_unpinned",
                        prop_schema(
                            "boolean",
                            "Promote unpinned entries meeting min_hits (default true)",
                        ),
                    ),
                    (
                        "prune_promoted",
                        prop_schema(
                            "boolean",
                            "Remove promoted entries from L0 working memory after .srk verification (default false)",
                        ),
                    ),
                    (
                        "auto_compact",
                        prop_schema(
                            "boolean",
                            "Automatically compact target store pack if 15% threshold triggers (default false)",
                        ),
                    ),
                ]),
                &[],
            ),
            tool_schema(
                "seark_workspace_sync",
                "Incrementally synchronizes the configured local Git worktree into a Tier-1 3-generation LSM .srk pack (.swst v1 manifest + base.srk + delta-NNNN.srk + complement tombstones.bin + automatic 15% lossless compaction) and hot-reloads it in place.",
                JsonValue::obj([
                    (
                        "force_rebuild",
                        prop_schema(
                            "boolean",
                            "If true, discards existing deltas and rebuilds generation-0 base.srk from scratch (default false)",
                        ),
                    ),
                    (
                        "force_compact",
                        prop_schema(
                            "boolean",
                            "If true, forces lossless compaction into generation-0 base.srk even below the 15% threshold (default false)",
                        ),
                    ),
                    (
                        "force_hash_check",
                        prop_schema(
                            "boolean",
                            "If true, re-verifies BLAKE3 content hashes even when (mtime_secs, byte_len) matches .swst (default false)",
                        ),
                    ),
                ]),
                &[],
            ),
            tool_schema(
                "seark_l2_search",
                "Executes parallel structured JSON meta-search across non-scraping official APIs (wikipedia [auto EN/JA], crates-io, github-repos, hn-algolia, plus keyed brave/tavily/serper/exa/custom-json), fuses rankings via Kani P10-verified Q0.16 Weighted RRF, enforces P7 token budgets, registers canonical URLs in the session P6 allowlist for seark_read_page, and optionally caches findings in L0 .smem working memory.",
                JsonValue::obj([
                    (
                        "query",
                        prop_schema(
                            "string",
                            "Search query in English, Japanese, or code identifiers",
                        ),
                    ),
                    (
                        "providers",
                        prop_schema(
                            "string",
                            "Optional comma-separated provider IDs (default: all ready configured & zero-key JSON providers)",
                        ),
                    ),
                    (
                        "top_k",
                        prop_schema(
                            "integer",
                            "Maximum fused hits to return (1..=25, default 5)",
                        ),
                    ),
                    (
                        "time_range",
                        prop_schema(
                            "string",
                            "Optional recency filter ('any' [default], 'day', 'week', 'month', 'year')",
                        ),
                    ),
                    (
                        "budget_tokens",
                        prop_schema(
                            "integer",
                            "Optional strict upper bound on packed_context & snippet tokens (P7 verified)",
                        ),
                    ),
                    (
                        "dedup_session",
                        prop_schema(
                            "boolean",
                            "If true, suppress redundant body snippets already delivered in this MCP session",
                        ),
                    ),
                    (
                        "save_to_memory",
                        prop_schema(
                            "boolean",
                            "If true, caches retrieved L2 findings into verified L0 working memory (.smem, 3-day TTL)",
                        ),
                    ),
                ]),
                &["query"],
            ),
        ];
        JsonValue::obj([("tools", JsonValue::Array(tools))])
    }

    fn handle_tools_call(
        &mut self,
        session_key: &str,
        id: &JsonRpcId,
        params: &JsonValue,
    ) -> JsonValue {
        let Some(tool_name) = params.get("name").and_then(JsonValue::as_str) else {
            return jsonrpc_err(
                id,
                JSONRPC_INVALID_PARAMS,
                "tools/call requires string 'name'",
                None,
            );
        };
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));

        let outcome = match tool_name {
            "seark_search" | "search" => self.tool_search(session_key, &args),
            "seark_read_chunk" | "read_chunk" => self.tool_read_chunk(&args),
            "seark_read_page" | "read_page" => self.tool_read_page(session_key, &args),
            "seark_pack_status" | "pack_status" => Ok(self.tool_pack_status(session_key)),
            "seark_memory_save" | "memory_save" => self.tool_memory_save(session_key, &args),
            "seark_memory_delete" | "memory_delete" => self.tool_memory_delete(&args),
            "seark_memory_status" | "memory_status" => Ok(self.tool_memory_status(&args)),
            "seark_memory_promote" | "memory_promote" => self.tool_memory_promote(&args),
            "seark_workspace_sync" | "workspace_sync" => self.tool_workspace_sync(&args),
            "seark_l2_search" | "l2_search" => self.tool_l2_search(session_key, &args),
            _ => {
                return jsonrpc_err(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    &format!("unknown tool '{tool_name}'"),
                    None,
                );
            }
        };

        match outcome {
            Ok(payload) => jsonrpc_ok(id, mcp_tool_result(&payload.to_json_string(), false)),
            Err(err_msg) => {
                let err_json = JsonValue::obj([("error", JsonValue::Str(err_msg))]);
                jsonrpc_ok(id, mcp_tool_result(&err_json.to_json_string(), true))
            }
        }
    }

    fn tool_search(&mut self, session_key: &str, args: &JsonValue) -> Result<JsonValue, String> {
        let query = args
            .get("query")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| "missing non-empty 'query' string".to_owned())?
            .to_owned();

        self.auto_refresh_worktree_if_due()?;

        let requested_l2_mode = match args.get("l2_mode").and_then(JsonValue::as_str) {
            Some(s) if !s.trim().is_empty() => L2Mode::parse(s).ok_or_else(|| {
                format!("invalid 'l2_mode' '{s}' (expected off, auto, or always)")
            })?,
            _ => self.config.l2_mode,
        };
        if self.config.l2_offline_airgap && requested_l2_mode != L2Mode::Off {
            return Err(
                "L2 external meta-search is disabled under --offline airgap mode".to_owned(),
            );
        }
        let effective_l2_mode = if self.config.l2_offline_airgap {
            L2Mode::Off
        } else {
            requested_l2_mode
        };

        let time_range = match args.get("time_range").and_then(JsonValue::as_str) {
            Some(s) if !s.trim().is_empty() => L2TimeRange::parse(s).ok_or_else(|| {
                format!("invalid 'time_range' '{s}' (expected any, day, week, month, or year)")
            })?,
            _ => L2TimeRange::Any,
        };
        let l2_provider_filter = args
            .get("l2_providers")
            .and_then(JsonValue::as_str)
            .map(parse_provider_csv)
            .filter(|v| !v.is_empty());
        let l2_cache_memory = args
            .get("l2_cache_memory")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let now_secs = self.effective_now_secs();
        let has_live_l0 =
            self.config.memory_enabled && self.l0_memory.stats(now_secs).live_entries > 0;
        let can_use_l2 = effective_l2_mode != L2Mode::Off && self.config.l2_executor.is_some();
        if self.mount_slice.is_empty()
            && self.worktree_pack.is_none()
            && !has_live_l0
            && !can_use_l2
        {
            return Err(
                "no .srk packs, workspace LSM pack, or live L0 working-memory entries are currently mounted"
                    .to_owned(),
            );
        }

        let top_k = args
            .get("top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(self.config.default_top_k)
            .clamp(1, 50);
        let max_per_url = args
            .get("max_per_url")
            .and_then(JsonValue::as_usize)
            .unwrap_or(self.config.default_max_per_url)
            .clamp(1, 10);
        let hard_scope_tag = args
            .get("scope")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let preferred_scope_tag = args
            .get("prefer_scope")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                self.config
                    .workspace_hints
                    .as_ref()
                    .and_then(|h| h.preferred_scope.clone())
            });

        let budget_tokens = args
            .get("budget_tokens")
            .and_then(JsonValue::as_usize)
            .map(|b| b.clamp(1, 131_072));
        let passthrough = args
            .get("passthrough")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let min_score_q16 = args
            .get("min_score_q16")
            .and_then(JsonValue::as_u64)
            .map(|v| v.min(65_536) as u32);
        let dedup_session = args
            .get("dedup_session")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let include_memory = args
            .get("include_memory")
            .and_then(JsonValue::as_bool)
            .unwrap_or(self.config.memory_enabled);

        let ranker_mode = match args.get("ranker").and_then(JsonValue::as_str) {
            Some(raw) => RankerMode::parse(raw)
                .ok_or_else(|| format!("invalid ranker '{raw}' (expected 'hybrid' or 'bm25')"))?,
            None => RankerMode::Hybrid,
        };

        let search_params = SearchParams {
            query: query.clone(),
            top_k,
            max_per_url,
            now_epoch_days: self.config.now_epoch_days,
            hard_scope_tag,
            preferred_scope_tag,
        };

        let l1_resp = if self.mount_slice.is_empty() && self.worktree_pack.is_none() {
            SearchResponse {
                hits: Vec::new(),
                live_candidate_count: 0,
                has_identifiers: false,
                should_fallback_to_l2: true,
                timings: SearchTimings::default(),
            }
        } else if let Some(ref wp) = self.worktree_pack {
            let ws_mount = mount_verified_bundle_fast(&wp.bundle)?;
            let mut combined = Vec::with_capacity(1 + self.mount_slice.len());
            combined.push(ws_mount);
            combined.extend(self.mount_slice.iter().cloned());
            search_packs_with_ranker(&combined, &search_params, self.kernels, ranker_mode)
                .map_err(|e| format!("L1 search failed: {e}"))?
        } else {
            search_packs_with_ranker(&self.mount_slice, &search_params, self.kernels, ranker_mode)
                .map_err(|e| format!("L1 search failed: {e}"))?
        };

        let local_resp = if include_memory && self.config.memory_enabled {
            let l0_resp = self
                .l0_memory
                .search(&search_params, now_secs)
                .map_err(|e| format!("L0 memory search failed: {e}"))?;
            merge_l0_and_l1_responses(l0_resp, l1_resp, top_k, max_per_url)
        } else {
            l1_resp
        };

        let mut l2_cached_count = 0usize;
        let (resp, l2_meta_json) = if let Some(ref exec) = self.config.l2_executor {
            let l2_rep = execute_l2_meta_search(
                exec.as_ref(),
                &self.config.l2_config,
                effective_l2_mode,
                l2_provider_filter.as_deref(),
                &query,
                top_k,
                time_range,
                self.config.now_epoch_days,
                &local_resp,
            );
            let merged = if l2_rep.dispatched {
                if l2_cache_memory && self.config.memory_enabled && !l2_rep.fused_hits.is_empty() {
                    l2_cached_count = cache_l2_hits_into_l0_memory(
                        &mut self.l0_memory,
                        &l2_rep.fused_hits,
                        now_secs,
                        top_k,
                    );
                    let _ = self.persist_memory_if_configured();
                }
                merge_local_and_l2_responses(local_resp, l2_rep.response, top_k, max_per_url)
            } else {
                local_resp
            };
            let meta = JsonValue::obj([
                (
                    "mode",
                    JsonValue::Str(effective_l2_mode.as_str().to_owned()),
                ),
                ("dispatched", JsonValue::Bool(l2_rep.dispatched)),
                ("gate_reason", JsonValue::Str(l2_rep.gate.reason.to_owned())),
                (
                    "providers_queried",
                    JsonValue::Uint(l2_rep.providers_queried as u64),
                ),
                (
                    "providers_succeeded",
                    JsonValue::Uint(l2_rep.providers_succeeded as u64),
                ),
                ("elapsed_us", JsonValue::Uint(l2_rep.total_elapsed_us)),
                ("cached_to_l0", JsonValue::Uint(l2_cached_count as u64)),
            ]);
            (merged, meta)
        } else {
            let meta = JsonValue::obj([
                (
                    "mode",
                    JsonValue::Str(effective_l2_mode.as_str().to_owned()),
                ),
                ("dispatched", JsonValue::Bool(false)),
                (
                    "gate_reason",
                    JsonValue::Str(
                        if self.config.l2_offline_airgap {
                            "offline_airgap"
                        } else {
                            "l2_disabled"
                        }
                        .to_owned(),
                    ),
                ),
                ("providers_queried", JsonValue::Uint(0)),
                ("providers_succeeded", JsonValue::Uint(0)),
                ("elapsed_us", JsonValue::Uint(0)),
                ("cached_to_l0", JsonValue::Uint(0)),
            ]);
            (local_resp, meta)
        };

        let pack_cfg = BudgetPackConfig {
            budget_tokens,
            passthrough,
            min_score_q16,
            dedup_session,
        };

        let packed = {
            let sess = self.session_state_mut(session_key);
            pack_search_hits(&resp, &pack_cfg, Some(&mut sess.seen_docs))
        };

        let mut urls_to_register = Vec::with_capacity(packed.hits.len());
        let mut hits_json = Vec::with_capacity(packed.hits.len());

        for (idx, ph) in packed.hits.iter().enumerate() {
            let h = &ph.hit;
            urls_to_register.push(h.meta.url.clone());
            let full_url = if h.meta.anchor.is_empty() {
                h.meta.url.clone()
            } else {
                format!("{}#{}", h.meta.url, h.meta.anchor)
            };
            let dref = h.doc.get();
            let mut hit_map = BTreeMap::new();
            hit_map.insert("rank".to_owned(), JsonValue::Uint((idx + 1) as u64));
            hit_map.insert(
                "score_q16".to_owned(),
                JsonValue::Uint(u64::from(h.score_q16.raw())),
            );
            hit_map.insert(
                "dense_q16".to_owned(),
                JsonValue::Uint(u64::from(h.dense_q16.raw())),
            );
            hit_map.insert(
                "sparse_q16".to_owned(),
                JsonValue::Uint(u64::from(h.sparse_q16.raw())),
            );
            hit_map.insert(
                "ident_q16".to_owned(),
                JsonValue::Uint(u64::from(h.ident_q16.raw())),
            );
            hit_map.insert(
                "fresh_q16".to_owned(),
                JsonValue::Uint(u64::from(h.fresh_q16.raw())),
            );
            hit_map.insert("url".to_owned(), JsonValue::Str(h.meta.url.clone()));
            hit_map.insert("anchor".to_owned(), JsonValue::Str(h.meta.anchor.clone()));
            hit_map.insert("full_url".to_owned(), JsonValue::Str(full_url));
            hit_map.insert("title".to_owned(), JsonValue::Str(h.meta.title.clone()));
            hit_map.insert(
                "breadcrumb".to_owned(),
                JsonValue::Str(h.meta.breadcrumb.clone()),
            );
            hit_map.insert(
                "doc_type".to_owned(),
                JsonValue::Str(h.meta.doc_type.clone()),
            );
            hit_map.insert(
                "scope_tag".to_owned(),
                JsonValue::Str(h.meta.scope_tag.clone()),
            );
            hit_map.insert(
                "pack_id_hash".to_owned(),
                JsonValue::Str(format!("{:016x}", h.pack_id_hash)),
            );
            hit_map.insert("gen_id".to_owned(), JsonValue::Uint(u64::from(dref.gen_id)));
            hit_map.insert(
                "local_doc_id".to_owned(),
                JsonValue::Uint(u64::from(dref.local_doc_id)),
            );
            let from_l0 = is_l0_memory_hit(h);
            let from_l2 = !from_l0 && is_l2_web_hit(h);
            let from_ws = !from_l0 && !from_l2 && is_workspace_code_url(&h.meta.url);
            if from_l0 && !ph.already_seen_in_session {
                let _ = self.l0_memory.reinforce_slot(dref.local_doc_id, now_secs);
            }
            hit_map.insert(
                "source_tier".to_owned(),
                JsonValue::Str(
                    if from_l0 {
                        "l0_memory"
                    } else if from_l2 {
                        "l2_web_json"
                    } else if from_ws {
                        "workspace_code"
                    } else {
                        "l1_pack"
                    }
                    .to_owned(),
                ),
            );
            hit_map.insert(
                "trust_level".to_owned(),
                JsonValue::Str(
                    if from_l0 {
                        "verified_l0_memory"
                    } else if from_l2 {
                        UNTRUSTED_EXTERNAL_WEB_TRUST_LEVEL
                    } else if from_ws {
                        "verified_workspace_code"
                    } else {
                        "verified_local_pack"
                    }
                    .to_owned(),
                ),
            );
            if ph.already_seen_in_session {
                hit_map.insert("already_seen_in_session".to_owned(), JsonValue::Bool(true));
            }
            if let Some(ref body) = ph.trimmed_body {
                hit_map.insert("body".to_owned(), JsonValue::Str(body.clone()));
            }
            hits_json.push(JsonValue::Object(hit_map));
        }

        // Register all canonical HTTP(S) and `seark://workspace/...` hit URLs in this session's P6 allowlist.
        let cap = self.config.allowlist_capacity;
        let sess = self.session_state_mut(session_key);
        let mut registered = 0u64;
        for u in &urls_to_register {
            if is_workspace_code_url(u) {
                if sess.register_workspace_url(u, cap) {
                    registered += 1;
                }
            } else if sess.allowlist.register_search_result_url(u).is_ok() {
                registered += 1;
            }
        }

        Ok(JsonValue::obj([
            ("query", JsonValue::Str(query)),
            ("has_identifiers", JsonValue::Bool(resp.has_identifiers)),
            (
                "live_candidates",
                JsonValue::Uint(resp.live_candidate_count as u64),
            ),
            ("l2_fallback", JsonValue::Bool(resp.should_fallback_to_l2)),
            ("l2_meta", l2_meta_json),
            ("passthrough", JsonValue::Bool(packed.passthrough_triggered)),
            (
                "packed_tokens",
                JsonValue::Uint(packed.packed_tokens as u64),
            ),
            (
                "skipped_seen_docs",
                JsonValue::Uint(packed.skipped_seen_docs as u64),
            ),
            ("packed_context", JsonValue::Str(packed.packed_context)),
            ("session_registered_urls", JsonValue::Uint(registered)),
            (
                "timings_us",
                JsonValue::obj([
                    ("stage1", JsonValue::Uint(resp.timings.stage1_us)),
                    ("stage2", JsonValue::Uint(resp.timings.stage2_us)),
                    ("stage3", JsonValue::Uint(resp.timings.stage3_us)),
                    ("total", JsonValue::Uint(resp.timings.total_us)),
                ]),
            ),
            ("hits", JsonValue::Array(hits_json)),
        ]))
    }

    fn tool_read_chunk(&self, args: &JsonValue) -> Result<JsonValue, String> {
        let max_chars = args
            .get("max_chars")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4_000)
            .clamp(64, 32_768);
        let budget_tokens = args
            .get("budget_tokens")
            .and_then(JsonValue::as_usize)
            .map(|b| b.clamp(1, 131_072));

        if let Some(raw_url) = args
            .get("url")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
        {
            let (base_url, frag) = raw_url
                .split_once('#')
                .map_or((raw_url, ""), |(b, f)| (b, f));
            let explicit_anchor = args
                .get("anchor")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(frag);
            let target_norm =
                canonicalize_http_url(base_url).unwrap_or_else(|_| base_url.to_ascii_lowercase());
            let now_secs = self.effective_now_secs();

            if self.config.memory_enabled {
                for (idx, rec) in self.l0_memory.entries().iter().enumerate() {
                    if rec.admit(idx as u32, now_secs).is_none() {
                        continue;
                    }
                    let rec_norm = canonicalize_http_url(&rec.url)
                        .unwrap_or_else(|_| rec.url.to_ascii_lowercase());
                    if rec_norm == target_norm
                        && (explicit_anchor.is_empty() || rec.anchor == explicit_anchor)
                    {
                        let char_capped = truncate_utf8(&rec.body, max_chars);
                        let body = Some(apply_optional_token_budget(char_capped, budget_tokens));
                        let meta = DecodedDocMeta {
                            url: rec.url.clone(),
                            anchor: rec.anchor.clone(),
                            title: rec.title.clone(),
                            breadcrumb: format!("L0-Memory[hits={}]", rec.hit_count),
                            doc_type: rec.doc_type.clone(),
                            scope_tag: rec.scope_tag.clone(),
                            scope_tag_id: 1,
                            updated_epoch_days: ((rec.last_reinforced_secs / 86_400)
                                .min(u64::from(u16::MAX)))
                                as u16,
                            doc_key_hash: canonicalize_url_key_hash(&rec.url),
                        };
                        return Ok(format_chunk_json(
                            self.l0_memory.pack_id_hash(),
                            L0_MEMORY_GEN_ID,
                            idx as u32,
                            &meta,
                            body,
                        ));
                    }
                }
            }

            if let Some(ref wp) = self.worktree_pack {
                let ws_mount = mount_verified_bundle_fast(&wp.bundle)?;
                if let Some(found) = find_live_chunk_by_url(
                    &ws_mount,
                    &target_norm,
                    explicit_anchor,
                    max_chars,
                    budget_tokens,
                )? {
                    return Ok(found);
                }
            }

            for desc in self.packs {
                if let Some(found) = find_live_chunk_by_url(
                    &desc.mount,
                    &target_norm,
                    explicit_anchor,
                    max_chars,
                    budget_tokens,
                )? {
                    return Ok(found);
                }
            }
            return Err("no live (non-tombstoned) chunk matched requested URL".to_owned());
        }

        let pack_hash_opt = match args.get("pack_id_hash").and_then(JsonValue::as_str) {
            Some(hex_str) if !hex_str.is_empty() => Some(
                u64::from_str_radix(hex_str.trim_start_matches("0x"), 16)
                    .map_err(|_| "invalid hex 'pack_id_hash'".to_owned())?,
            ),
            _ => None,
        };
        let gen_id = u16::try_from(
            args.get("gen_id")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| {
                    "provide either 'url' or ('gen_id' and 'local_doc_id')".to_owned()
                })?,
        )
        .map_err(|_| "gen_id out of u16 range".to_owned())?;
        let local_doc_id = u32::try_from(
            args.get("local_doc_id")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| "missing 'local_doc_id'".to_owned())?,
        )
        .map_err(|_| "local_doc_id out of u32 range".to_owned())?;

        if gen_id == L0_MEMORY_GEN_ID && self.config.memory_enabled {
            let now_secs = self.effective_now_secs();
            if let Some((_, rec)) = self.l0_memory.get_live(local_doc_id, now_secs) {
                let char_capped = truncate_utf8(&rec.body, max_chars);
                let body = Some(apply_optional_token_budget(char_capped, budget_tokens));
                let meta = DecodedDocMeta {
                    url: rec.url.clone(),
                    anchor: rec.anchor.clone(),
                    title: rec.title.clone(),
                    breadcrumb: format!("L0-Memory[hits={}]", rec.hit_count),
                    doc_type: rec.doc_type.clone(),
                    scope_tag: rec.scope_tag.clone(),
                    scope_tag_id: 1,
                    updated_epoch_days: ((rec.last_reinforced_secs / 86_400)
                        .min(u64::from(u16::MAX))) as u16,
                    doc_key_hash: canonicalize_url_key_hash(&rec.url),
                };
                return Ok(format_chunk_json(
                    self.l0_memory.pack_id_hash(),
                    L0_MEMORY_GEN_ID,
                    local_doc_id,
                    &meta,
                    body,
                ));
            }
            return Err(
                "P8 memory exclusion: requested L0 memory slot is expired, deleted, or missing"
                    .to_owned(),
            );
        }

        if let Some(ref wp) = self.worktree_pack {
            let ws_mount = mount_verified_bundle_fast(&wp.bundle)?;
            if let Some(found) = find_live_chunk_by_id(
                &ws_mount,
                pack_hash_opt,
                gen_id,
                local_doc_id,
                max_chars,
                budget_tokens,
            )? {
                return Ok(found);
            }
        }

        for desc in self.packs {
            if let Some(found) = find_live_chunk_by_id(
                &desc.mount,
                pack_hash_opt,
                gen_id,
                local_doc_id,
                max_chars,
                budget_tokens,
            )? {
                return Ok(found);
            }
        }

        Err("P2 tombstone exclusion: requested document is deleted or does not exist".to_owned())
    }

    fn tool_read_page(&mut self, session_key: &str, args: &JsonValue) -> Result<JsonValue, String> {
        let raw_url = args
            .get("url")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing required 'url' string".to_owned())?;

        let inline_frag = raw_url
            .split_once('#')
            .map(|(_, frag)| frag)
            .filter(|f| !f.is_empty());
        let anchor_opt: Option<String> = args
            .get("anchor")
            .and_then(JsonValue::as_str)
            .filter(|a| !a.is_empty())
            .or(inline_frag)
            .map(ToOwned::to_owned);
        let max_chars = args
            .get("max_chars")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4_000)
            .clamp(64, 32_768);
        let budget_tokens = args
            .get("budget_tokens")
            .and_then(JsonValue::as_usize)
            .map(|b| b.clamp(1, 131_072));
        let prefer_offline = args
            .get("prefer_offline")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);

        // Workspace Tier-1 `seark://workspace/...` offline P6-gated code reader:
        if is_workspace_code_url(raw_url) {
            let base_ws_url = raw_url.split('#').next().unwrap_or(raw_url).trim();
            if !self
                .session_state_mut(session_key)
                .is_workspace_url_approved(base_ws_url)
            {
                return Err(format!(
                    "P6 session allowlist violation: workspace URL '{base_ws_url}' was not returned by seark_search in this session"
                ));
            }
            if let Some((title, assembled, chunk_count)) =
                self.try_read_workspace_page(base_ws_url, anchor_opt.as_deref(), max_chars)?
            {
                let content = apply_optional_token_budget(assembled, budget_tokens);
                let content_tokens = estimate_tokens(&content) as u64;
                return Ok(JsonValue::obj([
                    ("url", JsonValue::Str(base_ws_url.to_owned())),
                    ("anchor", JsonValue::Str(anchor_opt.unwrap_or_default())),
                    ("title", JsonValue::Str(title)),
                    ("source", JsonValue::Str("local_workspace_lsm".to_owned())),
                    (
                        "trust_level",
                        JsonValue::Str("verified_workspace_code".to_owned()),
                    ),
                    ("chunks_merged", JsonValue::Uint(chunk_count as u64)),
                    ("content_tokens", JsonValue::Uint(content_tokens)),
                    ("content", JsonValue::Str(content)),
                ]));
            }
            return Err(format!(
                "P2 tombstone exclusion: workspace file '{base_ws_url}' has no live chunks"
            ));
        }

        // P6 MANDATORY WITNESS GATE: Reject any URL not registered by `seark_search` in this session!
        let approved: SessionApprovedUrl = self
            .session_state_mut(session_key)
            .allowlist
            .authorize(raw_url)
            .map_err(|e| format!("P6 session allowlist violation: {e}"))?;

        if prefer_offline
            && let Some((title, assembled, chunk_count)) =
                self.try_read_offline_page(&approved, anchor_opt.as_deref(), max_chars)?
        {
            let content = apply_optional_token_budget(assembled, budget_tokens);
            let content_tokens = estimate_tokens(&content) as u64;
            return Ok(JsonValue::obj([
                ("url", JsonValue::Str(approved.as_str().to_owned())),
                ("anchor", JsonValue::Str(anchor_opt.unwrap_or_default())),
                ("title", JsonValue::Str(title)),
                ("source", JsonValue::Str("local_srk_pack".to_owned())),
                (
                    "trust_level",
                    JsonValue::Str("verified_local_pack".to_owned()),
                ),
                ("chunks_merged", JsonValue::Uint(chunk_count as u64)),
                ("content_tokens", JsonValue::Uint(content_tokens)),
                ("content", JsonValue::Str(content)),
            ]));
        }

        let fetched =
            self.fetcher
                .fetch_session_url(&approved, anchor_opt.as_deref(), max_chars)?;
        let content = apply_optional_token_budget(fetched.extracted_text, budget_tokens);
        let content_tokens = estimate_tokens(&content) as u64;
        Ok(JsonValue::obj([
            ("url", JsonValue::Str(fetched.final_url)),
            ("anchor", JsonValue::Str(anchor_opt.unwrap_or_default())),
            ("title", JsonValue::Str(fetched.title)),
            ("content_type", JsonValue::Str(fetched.content_type)),
            ("source", JsonValue::Str("live_fetch".to_owned())),
            (
                "trust_level",
                JsonValue::Str(fetched.trust_level.to_owned()),
            ),
            ("content_tokens", JsonValue::Uint(content_tokens)),
            ("content", JsonValue::Str(content)),
        ]))
    }

    fn try_read_offline_page(
        &self,
        approved: &SessionApprovedUrl,
        anchor: Option<&str>,
        max_chars: usize,
    ) -> Result<Option<(String, String, usize)>, String> {
        let mut exact_matches: Vec<(String, String)> = Vec::new();
        let mut page_matches: Vec<(String, String)> = Vec::new();

        for desc in self.packs {
            for g_view in &desc.mount.generations {
                let hdr = g_view.header();
                if !hdr.flags.has_body_chunks() {
                    continue;
                }
                let Some(meta_slice) = g_view
                    .section_slice(SectionKind::CompactMetadata)
                    .map_err(|e| e.to_string())?
                else {
                    continue;
                };
                let Some(body_slice) = g_view
                    .section_slice(SectionKind::BodyChunks)
                    .map_err(|e| e.to_string())?
                else {
                    continue;
                };
                let meta_view = MetaSectionView::parse(meta_slice).map_err(|e| e.to_string())?;

                for doc_id in 0..hdr.num_docs {
                    if desc
                        .mount
                        .tombstones
                        .admit(DocRef {
                            gen_id: hdr.generation_id,
                            local_doc_id: doc_id,
                        })
                        .is_none()
                    {
                        continue;
                    }
                    let meta = meta_view
                        .decode_doc_meta(doc_id)
                        .map_err(|e| e.to_string())?;
                    let Ok(canon) = canonicalize_http_url(&meta.url) else {
                        continue;
                    };
                    if canon != approved.as_str() {
                        continue;
                    }
                    let body = decode_body_chunk(body_slice, doc_id).map_err(|e| e.to_string())?;
                    if let Some(wanted_anc) = anchor.filter(|a| !a.is_empty())
                        && meta.anchor == wanted_anc
                    {
                        exact_matches.push((meta.title.clone(), body.clone()));
                    }
                    page_matches.push((meta.title, body));
                }
            }
        }

        let chosen = if !exact_matches.is_empty() {
            exact_matches
        } else if anchor.is_none_or(str::is_empty) && !page_matches.is_empty() {
            page_matches
        } else {
            return Ok(None);
        };

        let title = chosen[0].0.clone();
        let count = chosen.len();
        let mut combined = String::new();
        for (idx, (t, b)) in chosen.into_iter().enumerate() {
            if idx > 0 {
                combined.push_str("\n\n");
            }
            if count > 1 && !t.is_empty() {
                combined.push_str("## ");
                combined.push_str(&t);
                combined.push('\n');
            }
            combined.push_str(&b);
            if combined.chars().count() >= max_chars {
                break;
            }
        }
        Ok(Some((title, truncate_utf8(&combined, max_chars), count)))
    }

    fn try_read_workspace_page(
        &self,
        base_ws_url: &str,
        anchor: Option<&str>,
        max_chars: usize,
    ) -> Result<Option<(String, String, usize)>, String> {
        let mut exact_matches: Vec<(String, String)> = Vec::new();
        let mut page_matches: Vec<(String, String)> = Vec::new();

        if let Some(ref wp) = self.worktree_pack {
            let ws_mount = mount_verified_bundle_fast(&wp.bundle)?;
            collect_live_chunks_for_exact_url(
                &ws_mount,
                base_ws_url,
                anchor,
                &mut exact_matches,
                &mut page_matches,
            )?;
        }
        for desc in self.packs {
            collect_live_chunks_for_exact_url(
                &desc.mount,
                base_ws_url,
                anchor,
                &mut exact_matches,
                &mut page_matches,
            )?;
        }

        let chosen = if !exact_matches.is_empty() {
            exact_matches
        } else if anchor.is_none_or(str::is_empty) && !page_matches.is_empty() {
            page_matches
        } else {
            return Ok(None);
        };

        let title = chosen[0].0.clone();
        let count = chosen.len();
        let mut combined = String::new();
        for (idx, (_, b)) in chosen.into_iter().enumerate() {
            if idx > 0 {
                combined.push('\n');
            }
            combined.push_str(&b);
            if combined.chars().count() >= max_chars {
                break;
            }
        }
        Ok(Some((title, truncate_utf8(&combined, max_chars), count)))
    }

    fn tool_pack_status(&mut self, session_key: &str) -> JsonValue {
        let mut pack_items =
            Vec::with_capacity(self.packs.len() + usize::from(self.worktree_pack.is_some()));
        let ws_status_json = if let Some(ref wp) = self.worktree_pack {
            let rep = wp.bundle.report();
            pack_items.push(JsonValue::obj([
                ("label", JsonValue::Str(wp.pack_id.clone())),
                ("active_rev", JsonValue::Str(wp.active_rev.clone())),
                (
                    "pack_id_hash",
                    JsonValue::Str(format!("{:016x}", rep.pack_id_hash)),
                ),
                ("base_docs", JsonValue::Uint(u64::from(rep.base_docs))),
                ("delta_count", JsonValue::Uint(rep.delta_count as u64)),
                ("delta_docs", JsonValue::Uint(rep.delta_docs)),
                ("deleted_docs", JsonValue::Uint(rep.deleted_docs)),
                ("live_docs", JsonValue::Uint(rep.live_docs)),
                ("compaction_needed", JsonValue::Bool(rep.compaction_needed)),
                ("has_body_chunks", JsonValue::Bool(true)),
                ("has_fine_dense", JsonValue::Bool(true)),
                ("dense_quant", JsonValue::Str("rabitq".to_owned())),
                ("tier", JsonValue::Str("workspace_code".to_owned())),
            ]));
            JsonValue::obj([
                ("enabled", JsonValue::Bool(true)),
                ("mounted", JsonValue::Bool(true)),
                ("pack_id", JsonValue::Str(wp.pack_id.clone())),
                ("active_rev", JsonValue::Str(wp.active_rev.clone())),
                ("live_docs", JsonValue::Uint(rep.live_docs)),
                ("delta_count", JsonValue::Uint(rep.delta_count as u64)),
                ("deleted_docs", JsonValue::Uint(rep.deleted_docs)),
                ("compaction_needed", JsonValue::Bool(rep.compaction_needed)),
            ])
        } else {
            JsonValue::obj([
                (
                    "enabled",
                    JsonValue::Bool(self.config.workspace_code_dir.is_some()),
                ),
                ("mounted", JsonValue::Bool(false)),
            ])
        };
        for desc in self.packs {
            let base_hdr = desc.mount.generations.first().map(|g| g.header());
            let has_body = base_hdr.is_some_and(|h| h.flags.has_body_chunks());
            let has_fine = base_hdr.is_some_and(|h| h.flags.has_fine_dense());
            let quant = base_hdr.map_or("unknown", |h| match h.dense_quant {
                seark_core::srk_format::DenseQuant::Binary1b => "binary1b",
                seark_core::srk_format::DenseQuant::RaBitQ => "rabitq",
                seark_core::srk_format::DenseQuant::Sq4 => "sq4",
                seark_core::srk_format::DenseQuant::Sq8 => "sq8",
            });
            pack_items.push(JsonValue::obj([
                ("label", JsonValue::Str(desc.label.clone())),
                (
                    "active_rev",
                    desc.active_rev
                        .as_ref()
                        .map_or(JsonValue::Null, |r| JsonValue::Str(r.clone())),
                ),
                (
                    "pack_id_hash",
                    JsonValue::Str(format!("{:016x}", desc.report.pack_id_hash)),
                ),
                (
                    "base_docs",
                    JsonValue::Uint(u64::from(desc.report.base_docs)),
                ),
                (
                    "delta_count",
                    JsonValue::Uint(desc.report.delta_count as u64),
                ),
                ("delta_docs", JsonValue::Uint(desc.report.delta_docs)),
                ("deleted_docs", JsonValue::Uint(desc.report.deleted_docs)),
                ("live_docs", JsonValue::Uint(desc.report.live_docs)),
                (
                    "compaction_needed",
                    JsonValue::Bool(desc.report.compaction_needed),
                ),
                ("has_body_chunks", JsonValue::Bool(has_body)),
                ("has_fine_dense", JsonValue::Bool(has_fine)),
                ("dense_quant", JsonValue::Str(quant.to_owned())),
            ]));
        }

        let hints_val = match &self.config.workspace_hints {
            Some(h) => JsonValue::obj([
                (
                    "suggested_packs",
                    JsonValue::Array(
                        h.suggested_packs
                            .iter()
                            .map(|s| JsonValue::Str(s.clone()))
                            .collect(),
                    ),
                ),
                (
                    "preferred_scope",
                    h.preferred_scope
                        .as_ref()
                        .map_or(JsonValue::Null, |s| JsonValue::Str(s.clone())),
                ),
                (
                    "detected_packages",
                    JsonValue::Uint(h.detected_packages.len() as u64),
                ),
            ]),
            None => JsonValue::Null,
        };

        let now_secs = self.effective_now_secs();
        let mem_stats = self.l0_memory.stats(now_secs);
        let ready_l2: Vec<JsonValue> = self
            .config
            .l2_config
            .active_providers(None)
            .into_iter()
            .map(|p| JsonValue::Str(p.id))
            .collect();
        let l2_status_json = JsonValue::obj([
            (
                "default_mode",
                JsonValue::Str(self.config.l2_mode.as_str().to_owned()),
            ),
            (
                "offline_airgap",
                JsonValue::Bool(self.config.l2_offline_airgap),
            ),
            (
                "executor_ready",
                JsonValue::Bool(self.config.l2_executor.is_some()),
            ),
            (
                "timeout_ms",
                JsonValue::Uint(self.config.l2_config.timeout_ms),
            ),
            ("ready_providers", JsonValue::Array(ready_l2)),
        ]);
        let sess = self.session_state_mut(session_key);
        let sid = sess.allowlist.session_id();
        let allow_len = sess.allowlist.len() as u64;
        let seen_len = sess.seen_docs.len() as u64;

        JsonValue::obj([
            ("pack_count", JsonValue::Uint(pack_items.len() as u64)),
            ("packs", JsonValue::Array(pack_items)),
            ("workspace_lsm", ws_status_json),
            ("l2_aggregator", l2_status_json),
            (
                "l0_memory",
                JsonValue::obj([
                    ("enabled", JsonValue::Bool(self.config.memory_enabled)),
                    (
                        "live_entries",
                        JsonValue::Uint(mem_stats.live_entries as u64),
                    ),
                    (
                        "pinned_entries",
                        JsonValue::Uint(mem_stats.pinned_entries as u64),
                    ),
                    (
                        "promotable_entries",
                        JsonValue::Uint(mem_stats.promotable_entries as u64),
                    ),
                    ("logical_clock", JsonValue::Uint(mem_stats.logical_clock)),
                ]),
            ),
            ("session_id", JsonValue::Str(format!("{sid:016x}"))),
            ("session_allowlist_count", JsonValue::Uint(allow_len)),
            ("session_seen_docs_count", JsonValue::Uint(seen_len)),
            ("workspace_hints", hints_val),
        ])
    }

    fn tool_memory_save(
        &mut self,
        session_key: &str,
        args: &JsonValue,
    ) -> Result<JsonValue, String> {
        let title = args
            .get("title")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty 'title' string".to_owned())?
            .to_owned();
        let body = args
            .get("body")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty 'body' string".to_owned())?
            .to_owned();
        let key = args
            .get("key")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let anchor = args
            .get("anchor")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let scope_tag = args
            .get("scope")
            .and_then(JsonValue::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| {
                self.config
                    .workspace_hints
                    .as_ref()
                    .and_then(|h| h.preferred_scope.clone())
            })
            .unwrap_or_default();
        let doc_type = args
            .get("doc_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("finding")
            .to_owned();
        let ttl_secs = args
            .get("ttl_secs")
            .and_then(JsonValue::as_u64)
            .map(|v| v.clamp(1, u64::from(u32::MAX)) as u32);
        let pinned = args
            .get("pinned")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let now_secs = self.effective_now_secs();
        let outcome = self.l0_memory.upsert(
            MemoryEntryInput {
                key,
                anchor,
                title,
                body,
                scope_tag,
                doc_type,
                ttl_secs,
                pinned,
            },
            now_secs,
        );
        let persisted = self.persist_memory_if_configured()?;

        if outcome.url.starts_with("http://") || outcome.url.starts_with("https://") {
            let sess = self.session_state_mut(session_key);
            let _ = sess.allowlist.register_search_result_url(&outcome.url);
        }

        Ok(JsonValue::obj([
            ("slot_id", JsonValue::Uint(u64::from(outcome.slot_id))),
            (
                "mem_key_hash",
                JsonValue::Str(format!("{:016x}", outcome.mem_key_hash)),
            ),
            ("url", JsonValue::Str(outcome.url)),
            ("anchor", JsonValue::Str(outcome.anchor)),
            ("was_updated", JsonValue::Bool(outcome.was_updated)),
            ("hit_count", JsonValue::Uint(u64::from(outcome.hit_count))),
            ("pinned", JsonValue::Bool(outcome.pinned)),
            ("logical_clock", JsonValue::Uint(outcome.logical_clock)),
            ("persisted", JsonValue::Bool(persisted)),
        ]))
    }

    fn tool_memory_delete(&mut self, args: &JsonValue) -> Result<JsonValue, String> {
        let key_opt = args
            .get("key")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let anchor = args.get("anchor").and_then(JsonValue::as_str).unwrap_or("");
        let hash_opt = match args
            .get("mem_key_hash")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(hex_str) => Some(
                u64::from_str_radix(hex_str.trim_start_matches("0x"), 16)
                    .map_err(|_| "invalid 16-hex 'mem_key_hash'".to_owned())?,
            ),
            None => None,
        };
        let run_gc = args.get("gc").and_then(JsonValue::as_bool).unwrap_or(false);

        if key_opt.is_none() && hash_opt.is_none() && !run_gc {
            return Err("provide 'key', 'mem_key_hash', or 'gc': true".to_owned());
        }

        let mut deleted = false;
        if let Some(h) = hash_opt {
            deleted |= self.l0_memory.delete_by_hash(h);
        }
        if let Some(k) = key_opt {
            deleted |= self.l0_memory.delete_by_key(k, anchor);
        }

        let now_secs = self.effective_now_secs();
        let purged_slots = if run_gc {
            self.l0_memory.gc_compact(now_secs)
        } else {
            0
        };
        let persisted = if deleted || purged_slots > 0 {
            self.persist_memory_if_configured()?
        } else {
            false
        };
        let stats = self.l0_memory.stats(now_secs);

        Ok(JsonValue::obj([
            ("deleted", JsonValue::Bool(deleted)),
            ("purged_slots", JsonValue::Uint(purged_slots as u64)),
            ("live_entries", JsonValue::Uint(stats.live_entries as u64)),
            ("logical_clock", JsonValue::Uint(stats.logical_clock)),
            ("persisted", JsonValue::Bool(persisted)),
        ]))
    }

    fn tool_memory_status(&self, args: &JsonValue) -> JsonValue {
        let include_entries = args
            .get("include_entries")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let limit = args
            .get("limit")
            .and_then(JsonValue::as_usize)
            .unwrap_or(20)
            .clamp(1, 100);
        let now_secs = self.effective_now_secs();
        let st = self.l0_memory.stats(now_secs);

        let mut live_items: Vec<(u32, u32, &seark_core::l0_memory::MemoryRecord)> = Vec::new();
        if include_entries {
            for (idx, rec) in self.l0_memory.entries().iter().enumerate() {
                if let Some(w) = rec.admit(idx as u32, now_secs) {
                    live_items.push((idx as u32, w.decay_q16().raw(), rec));
                }
            }
            live_items.sort_by(|a, b| {
                b.2.pinned
                    .cmp(&a.2.pinned)
                    .then_with(|| b.2.hit_count.cmp(&a.2.hit_count))
                    .then_with(|| b.2.last_reinforced_secs.cmp(&a.2.last_reinforced_secs))
            });
            live_items.truncate(limit);
        }

        let entries_json: Vec<JsonValue> = live_items
            .into_iter()
            .map(|(slot_id, decay_q16, rec)| {
                JsonValue::obj([
                    ("slot_id", JsonValue::Uint(u64::from(slot_id))),
                    (
                        "mem_key_hash",
                        JsonValue::Str(format!("{:016x}", rec.mem_key_hash)),
                    ),
                    ("title", JsonValue::Str(rec.title.clone())),
                    ("url", JsonValue::Str(rec.url.clone())),
                    ("anchor", JsonValue::Str(rec.anchor.clone())),
                    ("scope_tag", JsonValue::Str(rec.scope_tag.clone())),
                    ("doc_type", JsonValue::Str(rec.doc_type.clone())),
                    ("pinned", JsonValue::Bool(rec.pinned)),
                    ("hit_count", JsonValue::Uint(u64::from(rec.hit_count))),
                    ("decay_q16", JsonValue::Uint(u64::from(decay_q16))),
                    ("ttl_secs", JsonValue::Uint(u64::from(rec.ttl_secs))),
                ])
            })
            .collect();

        JsonValue::obj([
            (
                "workspace_id_hash",
                JsonValue::Str(format!("{:016x}", st.workspace_id_hash)),
            ),
            (
                "pack_id_hash",
                JsonValue::Str(format!("{:016x}", st.pack_id_hash)),
            ),
            ("logical_clock", JsonValue::Uint(st.logical_clock)),
            ("total_slots", JsonValue::Uint(st.total_slots as u64)),
            ("live_entries", JsonValue::Uint(st.live_entries as u64)),
            ("pinned_entries", JsonValue::Uint(st.pinned_entries as u64)),
            (
                "expired_entries",
                JsonValue::Uint(st.expired_entries as u64),
            ),
            (
                "deleted_entries",
                JsonValue::Uint(st.deleted_entries as u64),
            ),
            (
                "promotable_entries",
                JsonValue::Uint(st.promotable_entries as u64),
            ),
            ("entries", JsonValue::Array(entries_json)),
        ])
    }

    fn tool_memory_promote(&mut self, args: &JsonValue) -> Result<JsonValue, String> {
        let min_hits = args
            .get("min_hits")
            .and_then(JsonValue::as_u64)
            .map_or(DEFAULT_PROMOTE_MIN_HITS, |v| {
                v.clamp(1, u64::from(u16::MAX)) as u32 as u16
            });
        let include_unpinned = args
            .get("include_unpinned")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let prune_promoted = args
            .get("prune_promoted")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let auto_compact = args
            .get("auto_compact")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let disk_cfg = DiskPromoteConfig {
            min_hits,
            include_unpinned,
            prune_promoted,
            auto_compact,
        };
        let now_secs = self.effective_now_secs();

        if let Some(out_srk_str) = args
            .get("out_srk")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let pack_id = args
                .get("to_pack")
                .and_then(JsonValue::as_str)
                .unwrap_or("seark-memory");
            let rep = promote_l0_to_standalone_srk(
                &mut self.l0_memory,
                &PathBuf::from(out_srk_str),
                pack_id,
                &disk_cfg,
                now_secs,
            )
            .map_err(|e| e.to_string())?;
            if rep.pruned_from_l0 > 0 {
                let _ = self.persist_memory_if_configured()?;
            }
            return Ok(JsonValue::obj([
                ("mode", JsonValue::Str("standalone_srk".to_owned())),
                ("pack_id", JsonValue::Str(rep.pack_id)),
                (
                    "output_path",
                    JsonValue::Str(rep.output_path.to_string_lossy().into_owned()),
                ),
                (
                    "generation_id",
                    JsonValue::Uint(u64::from(rep.generation_id)),
                ),
                (
                    "promoted_docs",
                    JsonValue::Uint(u64::from(rep.promoted_docs)),
                ),
                ("total_live_docs", JsonValue::Uint(rep.total_live_docs)),
                ("pruned_from_l0", JsonValue::Uint(rep.pruned_from_l0 as u64)),
            ]));
        }

        if let Some(to_pack) = args
            .get("to_pack")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && let Some(ref store_dir) = self.config.store_dir
        {
            let rep = promote_l0_to_store_pack(
                &mut self.l0_memory,
                store_dir,
                to_pack,
                &disk_cfg,
                now_secs,
            )
            .map_err(|e| e.to_string())?;
            if rep.pruned_from_l0 > 0 {
                let _ = self.persist_memory_if_configured()?;
            }
            return Ok(JsonValue::obj([
                ("mode", JsonValue::Str("store_pack".to_owned())),
                ("pack_id", JsonValue::Str(rep.pack_id)),
                (
                    "active_rev",
                    rep.active_rev.map_or(JsonValue::Null, JsonValue::Str),
                ),
                (
                    "generation_id",
                    JsonValue::Uint(u64::from(rep.generation_id)),
                ),
                (
                    "promoted_docs",
                    JsonValue::Uint(u64::from(rep.promoted_docs)),
                ),
                ("total_live_docs", JsonValue::Uint(rep.total_live_docs)),
                ("pruned_from_l0", JsonValue::Uint(rep.pruned_from_l0 as u64)),
                ("compacted", JsonValue::Bool(rep.compacted)),
            ]));
        }

        let pack_label = args
            .get("to_pack")
            .and_then(JsonValue::as_str)
            .unwrap_or("seark-memory");
        let art = self
            .l0_memory
            .build_promoted_srk(
                &MemoryPromoteOptions {
                    pack_id_hash: xxh3_64(pack_label.as_bytes()),
                    min_hits,
                    include_unpinned,
                    default_scope_tag: pack_label.to_owned(),
                    ..MemoryPromoteOptions::default()
                },
                now_secs,
            )
            .map_err(|e| e.to_string())?;
        let mut pruned = 0usize;
        if prune_promoted {
            for kh in &art.promoted_keys {
                if self.l0_memory.delete_by_hash(*kh) {
                    pruned += 1;
                }
            }
        }
        Ok(JsonValue::obj([
            ("mode", JsonValue::Str("in_memory_srk".to_owned())),
            ("pack_id", JsonValue::Str(pack_label.to_owned())),
            (
                "generation_id",
                JsonValue::Uint(u64::from(art.generation_id)),
            ),
            ("promoted_docs", JsonValue::Uint(u64::from(art.num_docs))),
            ("srk_byte_len", JsonValue::Uint(art.srk_bytes.len() as u64)),
            ("pruned_from_l0", JsonValue::Uint(pruned as u64)),
        ]))
    }

    fn tool_workspace_sync(&mut self, args: &JsonValue) -> Result<JsonValue, String> {
        let force_rebuild = args
            .get("force_rebuild")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let force_compact = args
            .get("force_compact")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let force_hash_check = args
            .get("force_hash_check")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let rep = self.refresh_worktree_pack(force_rebuild, force_compact, force_hash_check)?;
        Ok(JsonValue::obj([
            ("pack_id", JsonValue::Str(rep.pack_id)),
            ("scope_tag", JsonValue::Str(rep.scope_tag)),
            ("active_rev", JsonValue::Str(rep.active_rev)),
            ("sync_seq", JsonValue::Uint(rep.sync_seq)),
            (
                "generation_id",
                JsonValue::Uint(u64::from(rep.generation_id)),
            ),
            ("delta_count", JsonValue::Uint(rep.delta_count as u64)),
            ("indexed_files", JsonValue::Uint(rep.indexed_files as u64)),
            (
                "fast_unchanged_files",
                JsonValue::Uint(rep.fast_unchanged_files as u64),
            ),
            (
                "hash_unchanged_files",
                JsonValue::Uint(rep.hash_unchanged_files as u64),
            ),
            (
                "updated_or_added_files",
                JsonValue::Uint(rep.updated_or_added_files as u64),
            ),
            ("deleted_files", JsonValue::Uint(rep.deleted_files as u64)),
            ("live_docs", JsonValue::Uint(rep.live_docs)),
            ("deleted_docs", JsonValue::Uint(rep.deleted_docs)),
            ("compacted", JsonValue::Bool(rep.compacted)),
            ("was_noop", JsonValue::Bool(rep.was_noop)),
            ("elapsed_us", JsonValue::Uint(rep.elapsed_micros as u64)),
        ]))
    }

    fn tool_l2_search(&mut self, session_key: &str, args: &JsonValue) -> Result<JsonValue, String> {
        if self.config.l2_offline_airgap {
            return Err("seark_l2_search is disabled under --offline airgap mode".to_owned());
        }
        let exec =
            self.config.l2_executor.clone().ok_or_else(|| {
                "L2 JSON executor is not configured on this MCP server".to_owned()
            })?;

        let query = args
            .get("query")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| "missing non-empty 'query' string".to_owned())?
            .to_owned();
        let top_k = args
            .get("top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(self.config.default_top_k)
            .clamp(1, 25);
        let time_range = match args.get("time_range").and_then(JsonValue::as_str) {
            Some(s) if !s.trim().is_empty() => L2TimeRange::parse(s).ok_or_else(|| {
                format!("invalid 'time_range' '{s}' (expected any, day, week, month, or year)")
            })?,
            _ => L2TimeRange::Any,
        };
        let provider_filter = args
            .get("providers")
            .and_then(JsonValue::as_str)
            .map(parse_provider_csv)
            .filter(|v| !v.is_empty());
        let budget_tokens = args
            .get("budget_tokens")
            .and_then(JsonValue::as_usize)
            .map(|b| b.clamp(1, 131_072));
        let dedup_session = args
            .get("dedup_session")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let save_to_memory = args
            .get("save_to_memory")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let dummy_local = SearchResponse {
            hits: Vec::new(),
            live_candidate_count: 0,
            has_identifiers: false,
            should_fallback_to_l2: true,
            timings: SearchTimings::default(),
        };

        let rep = execute_l2_meta_search(
            exec.as_ref(),
            &self.config.l2_config,
            L2Mode::Always,
            provider_filter.as_deref(),
            &query,
            top_k,
            time_range,
            self.config.now_epoch_days,
            &dummy_local,
        );

        let mut cached_to_l0 = 0usize;
        if save_to_memory && self.config.memory_enabled && !rep.fused_hits.is_empty() {
            let now_secs = self.effective_now_secs();
            cached_to_l0 =
                cache_l2_hits_into_l0_memory(&mut self.l0_memory, &rep.fused_hits, now_secs, top_k);
            let _ = self.persist_memory_if_configured();
        }

        let pack_cfg = BudgetPackConfig {
            budget_tokens,
            passthrough: false,
            min_score_q16: None,
            dedup_session,
        };
        let packed = {
            let sess = self.session_state_mut(session_key);
            pack_search_hits(&rep.response, &pack_cfg, Some(&mut sess.seen_docs))
        };

        let mut urls_to_register = Vec::with_capacity(packed.hits.len());
        let mut hits_json = Vec::with_capacity(packed.hits.len());
        for (idx, ph) in packed.hits.iter().enumerate() {
            let h = &ph.hit;
            urls_to_register.push(h.meta.url.clone());
            let fh_opt = rep
                .fused_hits
                .iter()
                .find(|fh| fh.canonical_url == h.meta.url);
            let providers_arr = fh_opt.map_or_else(Vec::new, |fh| {
                fh.providers
                    .iter()
                    .map(|p| JsonValue::Str(p.clone()))
                    .collect()
            });
            let best_rank = fh_opt.map_or(1, |fh| u64::from(fh.best_rank_1based));
            let mut hit_map = BTreeMap::new();
            hit_map.insert("rank".to_owned(), JsonValue::Uint((idx + 1) as u64));
            hit_map.insert(
                "score_q16".to_owned(),
                JsonValue::Uint(u64::from(h.score_q16.raw())),
            );
            hit_map.insert(
                "raw_rrf_q16".to_owned(),
                JsonValue::Uint(u64::from(h.sparse_q16.raw())),
            );
            hit_map.insert("url".to_owned(), JsonValue::Str(h.meta.url.clone()));
            hit_map.insert("title".to_owned(), JsonValue::Str(h.meta.title.clone()));
            hit_map.insert(
                "scope_tag".to_owned(),
                JsonValue::Str(h.meta.scope_tag.clone()),
            );
            hit_map.insert(
                "provider_count".to_owned(),
                JsonValue::Uint(providers_arr.len() as u64),
            );
            hit_map.insert("providers".to_owned(), JsonValue::Array(providers_arr));
            hit_map.insert("best_provider_rank".to_owned(), JsonValue::Uint(best_rank));
            hit_map.insert(
                "source_tier".to_owned(),
                JsonValue::Str("l2_web_json".to_owned()),
            );
            hit_map.insert(
                "trust_level".to_owned(),
                JsonValue::Str(UNTRUSTED_EXTERNAL_WEB_TRUST_LEVEL.to_owned()),
            );
            if let Some(ref body) = ph.trimmed_body {
                hit_map.insert("body".to_owned(), JsonValue::Str(body.clone()));
            }
            hits_json.push(JsonValue::Object(hit_map));
        }

        let sess = self.session_state_mut(session_key);
        let mut registered = 0u64;
        for u in &urls_to_register {
            if sess.allowlist.register_search_result_url(u).is_ok() {
                registered += 1;
            }
        }

        let diag_json: Vec<JsonValue> = rep
            .diagnostics
            .iter()
            .map(|d| {
                JsonValue::obj([
                    ("provider_id", JsonValue::Str(d.provider_id.clone())),
                    ("elapsed_us", JsonValue::Uint(d.elapsed_us)),
                    ("hit_count", JsonValue::Uint(d.hit_count as u64)),
                    (
                        "error",
                        d.error
                            .as_ref()
                            .map_or(JsonValue::Null, |e| JsonValue::Str(e.clone())),
                    ),
                ])
            })
            .collect();

        Ok(JsonValue::obj([
            ("query", JsonValue::Str(query)),
            (
                "providers_queried",
                JsonValue::Uint(rep.providers_queried as u64),
            ),
            (
                "providers_succeeded",
                JsonValue::Uint(rep.providers_succeeded as u64),
            ),
            ("raw_hit_count", JsonValue::Uint(rep.raw_hit_count as u64)),
            ("elapsed_us", JsonValue::Uint(rep.total_elapsed_us)),
            (
                "packed_tokens",
                JsonValue::Uint(packed.packed_tokens as u64),
            ),
            ("packed_context", JsonValue::Str(packed.packed_context)),
            ("session_registered_urls", JsonValue::Uint(registered)),
            ("cached_to_l0", JsonValue::Uint(cached_to_l0 as u64)),
            ("diagnostics", JsonValue::Array(diag_json)),
            ("hits", JsonValue::Array(hits_json)),
        ]))
    }
}

fn mount_verified_bundle_fast<'a>(bundle: &'a VerifiedPackBundle) -> Result<PackMount<'a>, String> {
    let base_view = SrkView::parse_structural(bundle.base_bytes()).map_err(|e| e.to_string())?;
    let mut delta_views = Vec::with_capacity(bundle.deltas().len());
    for d in bundle.deltas() {
        delta_views.push(SrkView::parse_structural(d.as_slice()).map_err(|e| e.to_string())?);
    }
    let tb_view = match bundle.tombstone_bytes() {
        Some(tb) => Some(TombstoneFileView::parse(tb).map_err(|e| e.to_string())?),
        None => None,
    };
    PackMount::new(base_view, delta_views, tb_view).map_err(|e| e.to_string())
}

fn find_live_chunk_by_url(
    mount: &PackMount<'_>,
    target_norm: &str,
    explicit_anchor: &str,
    max_chars: usize,
    budget_tokens: Option<usize>,
) -> Result<Option<JsonValue>, String> {
    for g_view in &mount.generations {
        let hdr = g_view.header();
        let Some(meta_slice) = g_view
            .section_slice(SectionKind::CompactMetadata)
            .map_err(|e| e.to_string())?
        else {
            continue;
        };
        let meta_view = MetaSectionView::parse(meta_slice).map_err(|e| e.to_string())?;
        for doc_id in 0..hdr.num_docs {
            if mount
                .tombstones
                .admit(DocRef {
                    gen_id: hdr.generation_id,
                    local_doc_id: doc_id,
                })
                .is_none()
            {
                continue;
            }
            let meta = meta_view
                .decode_doc_meta(doc_id)
                .map_err(|e| e.to_string())?;
            let doc_norm =
                canonicalize_http_url(&meta.url).unwrap_or_else(|_| meta.url.to_ascii_lowercase());
            if doc_norm == target_norm
                && (explicit_anchor.is_empty() || meta.anchor == explicit_anchor)
            {
                let body = if let Some(bs) = g_view
                    .section_slice(SectionKind::BodyChunks)
                    .map_err(|e| e.to_string())?
                {
                    let char_capped = truncate_utf8(
                        &decode_body_chunk(bs, doc_id).map_err(|e| e.to_string())?,
                        max_chars,
                    );
                    Some(apply_optional_token_budget(char_capped, budget_tokens))
                } else {
                    None
                };
                return Ok(Some(format_chunk_json(
                    mount.pack_id_hash,
                    hdr.generation_id,
                    doc_id,
                    &meta,
                    body,
                )));
            }
        }
    }
    Ok(None)
}

fn find_live_chunk_by_id(
    mount: &PackMount<'_>,
    pack_hash_opt: Option<u64>,
    gen_id: u16,
    local_doc_id: u32,
    max_chars: usize,
    budget_tokens: Option<usize>,
) -> Result<Option<JsonValue>, String> {
    if let Some(wanted) = pack_hash_opt
        && mount.pack_id_hash != wanted
    {
        return Ok(None);
    }
    let Some(live_ref) = mount.tombstones.admit(DocRef {
        gen_id,
        local_doc_id,
    }) else {
        return Ok(None);
    };
    let Some(g_view) = mount
        .generations
        .iter()
        .find(|g| g.header().generation_id == live_ref.get().gen_id)
    else {
        return Ok(None);
    };
    let meta_slice = g_view
        .section_slice(SectionKind::CompactMetadata)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "pack missing CompactMetadata section".to_owned())?;
    let meta = MetaSectionView::parse(meta_slice)
        .and_then(|mv| mv.decode_doc_meta(local_doc_id))
        .map_err(|e| e.to_string())?;
    let body = if let Some(bs) = g_view
        .section_slice(SectionKind::BodyChunks)
        .map_err(|e| e.to_string())?
    {
        let char_capped = truncate_utf8(
            &decode_body_chunk(bs, local_doc_id).map_err(|e| e.to_string())?,
            max_chars,
        );
        Some(apply_optional_token_budget(char_capped, budget_tokens))
    } else {
        None
    };
    Ok(Some(format_chunk_json(
        mount.pack_id_hash,
        gen_id,
        local_doc_id,
        &meta,
        body,
    )))
}

fn collect_live_chunks_for_exact_url(
    mount: &PackMount<'_>,
    wanted_url: &str,
    anchor: Option<&str>,
    exact_matches: &mut Vec<(String, String)>,
    page_matches: &mut Vec<(String, String)>,
) -> Result<(), String> {
    for g_view in &mount.generations {
        let hdr = g_view.header();
        if !hdr.flags.has_body_chunks() {
            continue;
        }
        let Some(meta_slice) = g_view
            .section_slice(SectionKind::CompactMetadata)
            .map_err(|e| e.to_string())?
        else {
            continue;
        };
        let Some(body_slice) = g_view
            .section_slice(SectionKind::BodyChunks)
            .map_err(|e| e.to_string())?
        else {
            continue;
        };
        let meta_view = MetaSectionView::parse(meta_slice).map_err(|e| e.to_string())?;

        for doc_id in 0..hdr.num_docs {
            if mount
                .tombstones
                .admit(DocRef {
                    gen_id: hdr.generation_id,
                    local_doc_id: doc_id,
                })
                .is_none()
            {
                continue;
            }
            let meta = meta_view
                .decode_doc_meta(doc_id)
                .map_err(|e| e.to_string())?;
            if meta.url != wanted_url {
                continue;
            }
            let body = decode_body_chunk(body_slice, doc_id).map_err(|e| e.to_string())?;
            if let Some(wanted_anc) = anchor.filter(|a| !a.is_empty())
                && meta.anchor == wanted_anc
            {
                exact_matches.push((meta.title.clone(), body.clone()));
            }
            page_matches.push((meta.title, body));
        }
    }
    Ok(())
}

fn format_chunk_json(
    pack_id_hash: u64,
    gen_id: u16,
    local_doc_id: u32,
    meta: &seark_core::section_codec::DecodedDocMeta,
    body: Option<String>,
) -> JsonValue {
    let trust_level = if gen_id == L0_MEMORY_GEN_ID {
        "verified_l0_memory"
    } else if is_workspace_code_url(&meta.url) {
        "verified_workspace_code"
    } else {
        "verified_local_pack"
    };
    JsonValue::obj([
        (
            "pack_id_hash",
            JsonValue::Str(format!("{pack_id_hash:016x}")),
        ),
        ("gen_id", JsonValue::Uint(u64::from(gen_id))),
        ("local_doc_id", JsonValue::Uint(u64::from(local_doc_id))),
        ("url", JsonValue::Str(meta.url.clone())),
        ("anchor", JsonValue::Str(meta.anchor.clone())),
        ("title", JsonValue::Str(meta.title.clone())),
        ("breadcrumb", JsonValue::Str(meta.breadcrumb.clone())),
        ("doc_type", JsonValue::Str(meta.doc_type.clone())),
        ("scope_tag", JsonValue::Str(meta.scope_tag.clone())),
        ("trust_level", JsonValue::Str(trust_level.to_owned())),
        ("body", body.map_or(JsonValue::Null, JsonValue::Str)),
    ])
}

fn mcp_tool_result(json_text: &str, is_error: bool) -> JsonValue {
    JsonValue::obj([
        (
            "content",
            JsonValue::Array(vec![JsonValue::obj([
                ("type", JsonValue::Str("text".to_owned())),
                ("text", JsonValue::Str(json_text.to_owned())),
            ])]),
        ),
        ("isError", JsonValue::Bool(is_error)),
    ])
}

fn tool_schema(
    name: &'static str,
    description: &'static str,
    properties: JsonValue,
    required: &[&'static str],
) -> JsonValue {
    JsonValue::obj([
        ("name", JsonValue::Str(name.to_owned())),
        ("description", JsonValue::Str(description.to_owned())),
        (
            "inputSchema",
            JsonValue::obj([
                ("type", JsonValue::Str("object".to_owned())),
                ("properties", properties),
                (
                    "required",
                    JsonValue::Array(
                        required
                            .iter()
                            .map(|r| JsonValue::Str((*r).to_owned()))
                            .collect(),
                    ),
                ),
            ]),
        ),
    ])
}

fn prop_schema(ty: &'static str, desc: &'static str) -> JsonValue {
    JsonValue::obj([
        ("type", JsonValue::Str(ty.to_owned())),
        ("description", JsonValue::Str(desc.to_owned())),
    ])
}

fn apply_optional_token_budget(text: String, budget_tokens: Option<usize>) -> String {
    match budget_tokens {
        Some(b) => truncate_to_token_budget(&text, b).0.to_owned(),
        None => text,
    }
}

fn truncate_utf8(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_owned(),
        None => s.to_owned(),
    }
}

// ============================================================================
// Transports: `--stdio` (Newline & Content-Length Auto-Framing) & `--http` Keep-Alive
// ============================================================================

/// Serves MCP JSON-RPC 2.0 over `reader` / `writer` (`--stdio`), automatically supporting
/// both newline-delimited JSON-RPC frames and LSP-style `Content-Length: N` headers.
pub fn serve_stdio<R: BufRead, W: Write, F: McpPageFetcher>(
    mut reader: R,
    mut writer: W,
    engine: &mut McpEngine<'_, F>,
) -> io::Result<()> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.len() >= 15 && trimmed[..15].eq_ignore_ascii_case("content-length:") {
            let len_str = trimmed[15..].trim();
            let content_len: usize = len_str.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid Content-Length integer")
            })?;
            if content_len > MAX_MCP_MESSAGE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "MCP stdio frame exceeds 4 MiB ceiling",
                ));
            }
            // Drain remaining header lines up to empty line.
            loop {
                let mut hdr_line = String::new();
                let hn = reader.read_line(&mut hdr_line)?;
                if hn == 0 || hdr_line.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body)?;
            let payload_str = String::from_utf8(body).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "MCP frame is not valid UTF-8")
            })?;
            if let Some(resp_val) = engine.handle_raw_json(STDIO_SESSION_KEY, &payload_str) {
                let encoded = resp_val.to_json_string();
                write!(
                    writer,
                    "Content-Length: {}\r\n\r\n{}",
                    encoded.len(),
                    encoded
                )?;
                writer.flush()?;
            }
        } else if let Some(resp_val) = engine.handle_raw_json(STDIO_SESSION_KEY, trimmed) {
            writeln!(writer, "{}", resp_val.to_json_string())?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// Binds an HTTP/1.1 Keep-Alive MCP listener (default `127.0.0.1:29484`).
pub fn serve_http<F: McpPageFetcher>(
    bind_addr: &str,
    engine: &mut McpEngine<'_, F>,
    max_requests: Option<usize>,
) -> io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    serve_http_on_listener(&listener, engine, max_requests)
}

/// Serves HTTP/1.1 Keep-Alive MCP requests on an already-bound [`TcpListener`].
/// Reuses a single `BufReader<TcpStream>` per connection so pipelined Keep-Alive
/// bytes are never lost.
pub fn serve_http_on_listener<F: McpPageFetcher>(
    listener: &TcpListener,
    engine: &mut McpEngine<'_, F>,
    max_requests: Option<usize>,
) -> io::Result<()> {
    let mut handled_total = 0usize;
    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
        let _ = stream.set_nodelay(true);

        let mut writer = stream.try_clone()?;
        let mut reader = BufReader::new(stream);

        for _ in 0..MAX_KEEPALIVE_REQUESTS_PER_CONN {
            let keep_open = handle_single_http_request(&mut reader, &mut writer, engine)?;
            if let Some(done) = keep_open {
                handled_total += 1;
                if let Some(limit) = max_requests
                    && handled_total >= limit
                {
                    return Ok(());
                }
                if !done {
                    break;
                }
            } else {
                break;
            }
        }
        if let Some(limit) = max_requests
            && handled_total >= limit
        {
            return Ok(());
        }
    }
    Ok(())
}

/// Returns `Ok(None)` on clean EOF before request line, `Ok(Some(keep_alive))` after handling 1 request.
fn handle_single_http_request<F: McpPageFetcher>(
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
    engine: &mut McpEngine<'_, F>,
) -> io::Result<Option<bool>> {
    let mut req_line = String::new();
    let n = match reader.read_line(&mut req_line) {
        Ok(n) => n,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 3 {
        write_http_response(writer, "400 Bad Request", None, b"bad request", false)?;
        return Ok(Some(false));
    }
    let method = parts[0];
    let path = parts[1];
    let version = parts[2];

    let mut content_len = 0usize;
    let mut keep_alive = version == "HTTP/1.1";
    let mut session_hdr: Option<String> = None;

    for _ in 0..128 {
        let mut hline = String::new();
        let hn = reader.read_line(&mut hline)?;
        if hn == 0 || hline.trim_end_matches(['\r', '\n']).is_empty() {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = val.parse().unwrap_or(0);
            } else if key.eq_ignore_ascii_case("connection") {
                if val.eq_ignore_ascii_case("close") {
                    keep_alive = false;
                } else if val.eq_ignore_ascii_case("keep-alive") {
                    keep_alive = true;
                }
            } else if key.eq_ignore_ascii_case("mcp-session-id") && !val.is_empty() {
                session_hdr = Some(val.to_owned());
            }
        }
    }

    if content_len > MAX_MCP_MESSAGE_BYTES {
        write_http_response(
            writer,
            "413 Payload Too Large",
            None,
            b"payload exceeds 4 MiB",
            false,
        )?;
        return Ok(Some(false));
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    if method == "GET" && path == "/healthz" {
        let status_json = JsonValue::obj([
            ("status", JsonValue::Str("ok".to_owned())),
            ("packs", JsonValue::Uint(engine.packs.len() as u64)),
        ])
        .to_json_string();
        write_http_response(writer, "200 OK", None, status_json.as_bytes(), keep_alive)?;
        return Ok(Some(keep_alive));
    }

    if method == "POST" && (path == "/mcp" || path == "/") {
        let session_id = session_hdr.unwrap_or_else(|| engine.mint_http_session_id());
        let Ok(payload_str) = String::from_utf8(body) else {
            let err = jsonrpc_err(
                &JsonRpcId::Null,
                JSONRPC_INTERNAL_ERROR,
                "invalid UTF-8 body",
                None,
            )
            .to_json_string();
            write_http_response(
                writer,
                "400 Bad Request",
                Some(&session_id),
                err.as_bytes(),
                keep_alive,
            )?;
            return Ok(Some(keep_alive));
        };

        match engine.handle_raw_json(&session_id, &payload_str) {
            Some(resp_val) => {
                let encoded = resp_val.to_json_string();
                write_http_response(
                    writer,
                    "200 OK",
                    Some(&session_id),
                    encoded.as_bytes(),
                    keep_alive,
                )?;
            }
            None => {
                write_http_response(writer, "202 Accepted", Some(&session_id), b"", keep_alive)?;
            }
        }
        return Ok(Some(keep_alive));
    }

    write_http_response(writer, "404 Not Found", None, b"not found", keep_alive)?;
    Ok(Some(keep_alive))
}

fn write_http_response(
    writer: &mut TcpStream,
    status: &str,
    session_id: Option<&str>,
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let sess_line = match session_id {
        Some(sid) => format!("Mcp-Session-Id: {sid}\r\n"),
        None => String::new(),
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n{sess_line}\r\n",
        body.len()
    );
    writer.write_all(head.as_bytes())?;
    if !body.is_empty() {
        writer.write_all(body)?;
    }
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use seark_core::rabitq::{encode_rabitq_doc, encode_sq4_doc};
    use seark_core::section_codec::{
        DocMetaInput, build_body_section, build_ident_section, build_metadata_section,
        build_sparse_section, encode_text_dense_f32, tokenize_sparse_terms,
    };
    use seark_core::srk_format::{DenseQuant, SrkFlags, SrkView};
    use seark_core::srk_writer::{
        SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset,
    };
    use seark_core::tombstone::{TombstoneFileBuilder, TombstoneFileView};
    use std::thread;

    struct MockLiveFetcher;
    impl McpPageFetcher for MockLiveFetcher {
        fn fetch_session_url(
            &mut self,
            approved: &SessionApprovedUrl,
            anchor: Option<&str>,
            _max_chars: usize,
        ) -> Result<ExternalFetchedPage, String> {
            Ok(ExternalFetchedPage {
                final_url: approved.as_str().to_owned(),
                title: "Live Fetched Page".to_owned(),
                content_type: "text/html".to_owned(),
                extracted_text: format!("live content anchor={:?}", anchor),
                trust_level: "untrusted_external",
            })
        }
    }

    fn build_test_srk_bytes(with_body: bool) -> (Vec<u8>, Vec<u8>) {
        let dim = 64usize;
        let docs = [
            (
                "https://doc.rust-lang.org/std/vec/struct.Vec.html",
                "method.push",
                "std::vec::Vec::push",
                "pub fn push(&mut self, value: T) appends to Vec",
            ),
            (
                "https://doc.rust-lang.org/std/deleted.html",
                "",
                "std::deleted_fn",
                "secret deleted body",
            ),
        ];
        let n = docs.len() as u32;
        let mut coarse = Vec::new();
        let mut fine = Vec::new();
        let mut sparse = Vec::new();
        let mut idents = Vec::new();
        let mut metas = Vec::new();
        let mut bodies = Vec::new();
        for &(url, anchor, title, body) in &docs {
            let txt = format!("{title} {body}");
            let emb = encode_text_dense_f32(&txt, dim);
            coarse.extend_from_slice(&encode_rabitq_doc(&emb));
            fine.extend_from_slice(&encode_sq4_doc(&emb));
            sparse.push(tokenize_sparse_terms(&txt));
            idents.push(txt);
            metas.push(DocMetaInput {
                url: url.to_owned(),
                anchor: anchor.to_owned(),
                title: title.to_owned(),
                breadcrumb: "std::vec".to_owned(),
                doc_type: "method".to_owned(),
                updated_epoch_days: 20_500,
                scope_tag: "rust-std".to_owned(),
            });
            bodies.push(body);
        }
        let id_refs: Vec<&str> = idents.iter().map(String::as_str).collect();
        let (id_cnt, id_payload) = build_ident_section(&id_refs);

        let mut bits = SrkFlags::UNIT_NORM_DENSE | SrkFlags::HAS_FINE_DENSE;
        if with_body {
            bits |= SrkFlags::HAS_BODY_CHUNKS;
        }
        let mut sections = vec![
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
        ];
        if with_body {
            sections.push(SrkSectionInput {
                kind: SectionKind::BodyChunks,
                flags: 0,
                elem_count: u64::from(n),
                payload: build_body_section(&bodies),
            });
        }
        let srk = SrkBuilder::build_pack(
            &SrkPackMeta {
                flags: SrkFlags::from_bits(bits).unwrap(),
                num_docs: n,
                dense_dim: dim as u16,
                dense_quant: DenseQuant::RaBitQ,
                model_id_hash: xxh3_64(b"m"),
                generation_id: 0,
                pack_id_hash: xxh3_64(b"rust-std"),
            },
            sections,
        )
        .unwrap();

        let mut tb = TombstoneFileBuilder::new(xxh3_64(b"rust-std"), 1);
        tb.add_generation(0, 2, &[1]).unwrap(); // Tombstone doc 1!
        (srk, tb.build().unwrap())
    }

    #[test]
    fn stdio_mcp_p2_and_p6_enforcement_and_content_length_framing() {
        let (srk_bytes, tb_bytes) = build_test_srk_bytes(true);
        let view = SrkView::parse(&srk_bytes).unwrap();
        let tb_view = TombstoneFileView::parse(&tb_bytes).unwrap();
        let mount = PackMount::new(view, Vec::new(), Some(tb_view)).unwrap();
        let desc = [MountedPackDescriptor {
            label: "rust-std".to_owned(),
            active_rev: Some("rev-001".to_owned()),
            report: BundleVerifyReport {
                pack_id_hash: xxh3_64(b"rust-std"),
                model_id_hash: xxh3_64(b"m"),
                base_docs: 2,
                delta_count: 0,
                delta_docs: 0,
                deleted_docs: 1,
                live_docs: 1,
                compaction_needed: true,
                elapsed_micros: 12,
            },
            mount,
        }];

        let mut engine = McpEngine::new(
            &desc,
            SearchKernels::default(),
            McpServerConfig::default(),
            MockLiveFetcher,
        );

        let input = "\
{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\"}}\n\
{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n\
{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_read_page\",\"arguments\":{\"url\":\"https://doc.rust-lang.org/std/vec/struct.Vec.html#method.push\"}}}\n\
{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_read_chunk\",\"arguments\":{\"gen_id\":0,\"local_doc_id\":1}}}\n\
{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"std::vec::Vec::push\"}}}\n\
{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_read_page\",\"arguments\":{\"url\":\"https://doc.rust-lang.org/std/vec/struct.Vec.html#method.push\"}}}\n";

        let mut output = Vec::new();
        serve_stdio(BufReader::new(input.as_bytes()), &mut output, &mut engine).unwrap();
        let out_str = String::from_utf8(output).unwrap();
        let lines: Vec<&str> = out_str.lines().collect();
        // Notification produced no line -> exactly 5 response lines!
        assert_eq!(lines.len(), 5);

        // id=2: seark_read_page BEFORE search MUST fail P6!
        let r2 = parse_json(lines[1]).unwrap();
        assert_eq!(
            r2.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(true)
        );

        // id=3: seark_read_chunk on tombstoned doc 1 MUST fail P2!
        let r3 = parse_json(lines[2]).unwrap();
        assert_eq!(
            r3.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(true)
        );

        // id=4: seark_search succeeds and registers Vec.html in session allowlist.
        let r4 = parse_json(lines[3]).unwrap();
        assert_eq!(
            r4.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(false)
        );

        // id=5: seark_read_page AFTER search now succeeds offline from local .srk!
        let r5 = parse_json(lines[4]).unwrap();
        assert_eq!(
            r5.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(false)
        );
        let text5 = r5
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        assert!(text5.contains("local_srk_pack"));
        assert!(text5.contains("pub fn push(&mut self, value: T)"));

        // Also verify Content-Length LSP framing!
        let body_ping = "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"ping\"}";
        let framed = format!("Content-Length: {}\r\n\r\n{}", body_ping.len(), body_ping);
        let mut framed_out = Vec::new();
        serve_stdio(
            BufReader::new(framed.as_bytes()),
            &mut framed_out,
            &mut engine,
        )
        .unwrap();
        let framed_str = String::from_utf8(framed_out).unwrap();
        assert!(framed_str.starts_with("Content-Length: "));
    }

    #[test]
    fn http_keepalive_multi_session_p6_isolation() {
        let (srk_bytes, tb_bytes) = build_test_srk_bytes(false); // embed_url_only -> hits MockLiveFetcher!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = thread::spawn(move || {
            let view = SrkView::parse(&srk_bytes).unwrap();
            let tb_view = TombstoneFileView::parse(&tb_bytes).unwrap();
            let mount = PackMount::new(view, Vec::new(), Some(tb_view)).unwrap();
            let desc = [MountedPackDescriptor {
                label: "rust-std".to_owned(),
                active_rev: None,
                report: BundleVerifyReport {
                    pack_id_hash: xxh3_64(b"rust-std"),
                    model_id_hash: xxh3_64(b"m"),
                    base_docs: 2,
                    delta_count: 0,
                    delta_docs: 0,
                    deleted_docs: 1,
                    live_docs: 1,
                    compaction_needed: false,
                    elapsed_micros: 10,
                },
                mount,
            }];
            let mut engine = McpEngine::new(
                &desc,
                SearchKernels::default(),
                McpServerConfig::default(),
                MockLiveFetcher,
            );
            serve_http_on_listener(&listener, &mut engine, Some(3)).unwrap();
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let mut reader = BufReader::new(client.try_clone().unwrap());

        // Request 1 (Session A): search -> registers Vec.html in Session A only.
        let b1 = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"search\",\"arguments\":{\"query\":\"std::vec::Vec::push\"}}}";
        write!(
            client,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: sess-A\r\nContent-Length: {}\r\n\r\n{}",
            b1.len(),
            b1
        )
        .unwrap();
        let resp1 = seark_io::fetcher::read_raw_http_response(&mut reader, 65_536).unwrap();
        assert_eq!(resp1.status, 200);

        // Request 2 on SAME Keep-Alive socket (Session B!): read_page MUST fail P6!
        let b2 = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"read_page\",\"arguments\":{\"url\":\"https://doc.rust-lang.org/std/vec/struct.Vec.html\"}}}";
        write!(
            client,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: sess-B\r\nContent-Length: {}\r\n\r\n{}",
            b2.len(),
            b2
        )
        .unwrap();
        let resp2 = seark_io::fetcher::read_raw_http_response(&mut reader, 65_536).unwrap();
        let j2 = parse_json(&String::from_utf8(resp2.body).unwrap()).unwrap();
        assert_eq!(
            j2.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(true)
        );

        // Request 3 on SAME Keep-Alive socket (Session A): read_page SUCCEEDS via MockLiveFetcher!
        write!(
            client,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: sess-A\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            b2.len(),
            b2
        )
        .unwrap();
        let resp3 = seark_io::fetcher::read_raw_http_response(&mut reader, 65_536).unwrap();
        let s3 = String::from_utf8(resp3.body).unwrap();
        assert!(s3.contains("untrusted_external"));
        assert!(s3.contains("\"isError\":false"));

        handle.join().unwrap();
    }

    #[test]
    fn katakana_cross_script_budget_passthrough_and_session_dedup_mcp() {
        let (srk_bytes, tb_bytes) = build_test_srk_bytes(true);
        let report = seark_io::BundleVerifyReport {
            pack_id_hash: xxh3_64(b"rust-std"),
            model_id_hash: xxh3_64(b"m"),
            base_docs: 2,
            delta_count: 0,
            delta_docs: 0,
            deleted_docs: 1,
            live_docs: 1,
            compaction_needed: true,
            elapsed_micros: 10,
        };
        let mount = PackMount::new(
            seark_core::srk_format::SrkView::parse(&srk_bytes).unwrap(),
            Vec::new(),
            Some(seark_core::tombstone::TombstoneFileView::parse(&tb_bytes).unwrap()),
        )
        .unwrap();
        let descs = [MountedPackDescriptor {
            label: "rust-std".to_owned(),
            active_rev: Some("rev1".to_owned()),
            report,
            mount,
        }];
        let mut engine = McpEngine::new(
            &descs,
            SearchKernels::default(),
            McpServerConfig::default(),
            NoopOfflineFetcher,
        );

        // 1. Space-free Japanese Katakana query ("ベクタにプッシュする") hits English `std::vec::Vec::push`!
        let r1 = engine
            .handle_raw_json(
                "sess-ja",
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"ベクタにプッシュする\",\"budget_tokens\":60,\"dedup_session\":true}}}",
            )
            .unwrap();
        let text1 = r1
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p1 = parse_json(text1).unwrap();
        assert_eq!(
            p1.get("passthrough").and_then(JsonValue::as_bool),
            Some(false)
        );
        assert!(p1.get("packed_tokens").and_then(JsonValue::as_u64).unwrap() <= 60);
        let hits1 = p1.get("hits").and_then(JsonValue::as_array).unwrap();
        assert_eq!(hits1.len(), 1);
        assert_eq!(
            hits1[0].get("title").and_then(JsonValue::as_str),
            Some("std::vec::Vec::push")
        );
        assert!(hits1[0].get("body").is_some());

        // 2. Second identical query in same session with dedup_session=true omits duplicate body!
        let r2 = engine
            .handle_raw_json(
                "sess-ja",
                "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"ベクタにプッシュする\",\"budget_tokens\":60,\"dedup_session\":true}}}",
            )
            .unwrap();
        let text2 = r2
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p2 = parse_json(text2).unwrap();
        assert_eq!(
            p2.get("skipped_seen_docs").and_then(JsonValue::as_u64),
            Some(1)
        );
        let hits2 = p2.get("hits").and_then(JsonValue::as_array).unwrap();
        assert_eq!(
            hits2[0]
                .get("already_seen_in_session")
                .and_then(JsonValue::as_bool),
            Some(true)
        );
        assert!(hits2[0].get("body").is_none());

        // 3. Unrelated query with passthrough=true & high min_score_q16 returns 0 tokens!
        let r3 = engine
            .handle_raw_json(
                "sess-ja",
                "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"unrelated quantum toaster\",\"passthrough\":true,\"min_score_q16\":55000}}}",
            )
            .unwrap();
        let text3 = r3
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p3 = parse_json(text3).unwrap();
        assert_eq!(
            p3.get("passthrough").and_then(JsonValue::as_bool),
            Some(true)
        );
        assert_eq!(p3.get("packed_tokens").and_then(JsonValue::as_u64), Some(0));
        assert_eq!(
            p3.get("hits")
                .and_then(JsonValue::as_array)
                .map(<[JsonValue]>::len),
            Some(0)
        );
    }

    #[test]
    fn mcp_l0_working_memory_save_katakana_search_promote_and_delete() {
        let mut engine = McpEngine::new(
            &[],
            SearchKernels::default(),
            McpServerConfig {
                now_epoch_secs_override: Some(1_760_000_000),
                ..McpServerConfig::default()
            },
            NoopOfflineFetcher,
        );

        let r_save = engine
            .handle_raw_json(
                "sess-mem",
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_memory_save\",\"arguments\":{\"key\":\"seark_core::l0_memory::compute_ttl_decay_q16\",\"title\":\"compute_ttl_decay_q16 Q0.16 decay invariant\",\"body\":\"Uses integer shift-divide without floats; pinned entries return 65536.\",\"scope\":\"seark\",\"pinned\":true}}}",
            )
            .unwrap();
        let t_save = r_save
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p_save = parse_json(t_save).unwrap();
        assert_eq!(p_save.get("hit_count").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(
            p_save.get("pinned").and_then(JsonValue::as_bool),
            Some(true)
        );

        let r_search = engine
            .handle_raw_json(
                "sess-mem",
                "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"コンピュートのディケイ\",\"budget_tokens\":120}}}",
            )
            .unwrap();
        let t_search = r_search
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p_search = parse_json(t_search).unwrap();
        let hits = p_search.get("hits").and_then(JsonValue::as_array).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].get("source_tier").and_then(JsonValue::as_str),
            Some("l0_memory")
        );
        assert_eq!(
            hits[0].get("trust_level").and_then(JsonValue::as_str),
            Some("verified_l0_memory")
        );

        let r_prom = engine
            .handle_raw_json(
                "sess-mem",
                "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_memory_promote\",\"arguments\":{\"to_pack\":\"seark\",\"prune_promoted\":true}}}",
            )
            .unwrap();
        let t_prom = r_prom
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p_prom = parse_json(t_prom).unwrap();
        assert_eq!(
            p_prom.get("promoted_docs").and_then(JsonValue::as_u64),
            Some(1)
        );
        assert_eq!(
            p_prom.get("pruned_from_l0").and_then(JsonValue::as_u64),
            Some(1)
        );
    }

    #[test]
    fn mcp_live_worktree_auto_sync_katakana_hot_reload_p6_and_force_compact() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("seark_mcp_ws_{}_{nanos}", std::process::id()));
        let ws_dir = root.join("live-proj");
        let store_dir = root.join("store");
        std::fs::create_dir_all(ws_dir.join("src")).unwrap();

        std::fs::write(
            ws_dir.join("src/router.rs"),
            "\
pub fn execute_hybrid_worktree_router(input: &str) -> usize {
    input.len()
}
",
        )
        .unwrap();
        // Put 10 live functions in `helper.rs` so editing `router.rs` (`1 / 11` = 9.1% < 15%)
        // stays as an active `delta-0001.srk` generation until step 5's `force_compact: true`!
        std::fs::write(
            ws_dir.join("src/helper.rs"),
            "\
pub fn helper_stage_one() -> u32 { 1 }
pub fn helper_stage_two() -> u32 { 2 }
pub fn helper_stage_three() -> u32 { 3 }
pub fn helper_stage_four() -> u32 { 4 }
pub fn helper_stage_five() -> u32 { 5 }
pub fn helper_stage_six() -> u32 { 6 }
pub fn helper_stage_seven() -> u32 { 7 }
pub fn helper_stage_eight() -> u32 { 8 }
pub fn helper_stage_nine() -> u32 { 9 }
pub fn helper_stage_ten() -> u32 { 10 }
",
        )
        .unwrap();

        let mut engine = McpEngine::new(
            &[],
            SearchKernels::default(),
            McpServerConfig {
                store_dir: Some(store_dir),
                workspace_code_dir: Some(ws_dir.clone()),
                workspace_auto_sync: true,
                workspace_dense_dim: 64,
                workspace_debounce_ms: 0,
                ..McpServerConfig::default()
            },
            NoopOfflineFetcher,
        );

        // 1. P6 gate rejects `seark_read_page` on an unsearched `seark://workspace/...` URL!
        let r_unauth = engine
            .handle_raw_json(
                "sess-ws",
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_read_page\",\"arguments\":{\"url\":\"seark://workspace/src/router.rs\"}}}",
            )
            .unwrap();
        assert_eq!(
            r_unauth
                .get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(true)
        );

        // 2. First `seark_search` in Katakana auto-syncs `gen = 0` and returns `workspace_code`!
        let r_s1 = engine
            .handle_raw_json(
                "sess-ws",
                "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"エクゼキュートハイブリッドワークツリールーター\"}}}",
            )
            .unwrap();
        let t_s1 = r_s1
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p_s1 = parse_json(t_s1).unwrap();
        let hits1 = p_s1.get("hits").and_then(JsonValue::as_array).unwrap();
        assert!(!hits1.is_empty());
        assert_eq!(
            hits1[0].get("source_tier").and_then(JsonValue::as_str),
            Some("workspace_code")
        );
        assert_eq!(
            hits1[0].get("trust_level").and_then(JsonValue::as_str),
            Some("verified_workspace_code")
        );

        // 3. `seark_read_page` on the returned `seark://workspace/src/router.rs` now succeeds offline!
        let r_page = engine
            .handle_raw_json(
                "sess-ws",
                "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_read_page\",\"arguments\":{\"url\":\"seark://workspace/src/router.rs\"}}}",
            )
            .unwrap();
        let t_page = r_page
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        assert!(t_page.contains("local_workspace_lsm"));
        assert!(t_page.contains("execute_hybrid_worktree_router"));

        // 4. Live-edit `src/router.rs` on disk -> next `seark_search` hot-reloads `delta-0001.srk`
        //    and tombstones `execute_hybrid_worktree_router` without restarting MCP!
        std::fs::write(
            ws_dir.join("src/router.rs"),
            "\
pub fn hot_reloaded_katakana_dispatcher(payload: &[u8]) -> usize {
    payload.len() + 7
}
",
        )
        .unwrap();

        let r_s2 = engine
            .handle_raw_json(
                "sess-ws",
                "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"ホットリローデッドカタカナディスパッチャー\"}}}",
            )
            .unwrap();
        let t_s2 = r_s2
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p_s2 = parse_json(t_s2).unwrap();
        let hits2 = p_s2.get("hits").and_then(JsonValue::as_array).unwrap();
        assert!(!hits2.is_empty());
        assert_eq!(hits2[0].get("gen_id").and_then(JsonValue::as_u64), Some(1));
        assert!(
            hits2[0]
                .get("title")
                .and_then(JsonValue::as_str)
                .unwrap()
                .contains("hot_reloaded_katakana_dispatcher")
        );

        // 5. Explicit `seark_workspace_sync` with `force_compact: true` collapses `delta-0001.srk` -> `gen_id = 0`!
        let r_sync = engine
            .handle_raw_json(
                "sess-ws",
                "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_workspace_sync\",\"arguments\":{\"force_compact\":true}}}",
            )
            .unwrap();
        let t_sync = r_sync
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let p_sync = parse_json(t_sync).unwrap();
        assert_eq!(
            p_sync.get("compacted").and_then(JsonValue::as_bool),
            Some(true)
        );
        assert_eq!(
            p_sync.get("generation_id").and_then(JsonValue::as_u64),
            Some(0)
        );

        seark_io::registry::clear_readonly_tree(&root);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_l2_auto_confidence_shield_parallel_rrf_fallback_p6_and_l0_cache() {
        use seark_core::l2_aggregator::L2RawHit;
        use seark_io::l2_providers::L2ProviderSpec;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingMockL2 {
            calls: AtomicUsize,
        }

        impl L2JsonExecutor for CountingMockL2 {
            fn execute_provider(
                &self,
                spec: &L2ProviderSpec,
                _query: &str,
                _limit: usize,
                _time_range: L2TimeRange,
                _timeout_ms: u64,
            ) -> Result<Vec<L2RawHit>, String> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                match spec.id.as_str() {
                    "wikipedia" => Ok(vec![L2RawHit {
                        provider_id: "wikipedia".to_owned(),
                        provider_weight_q16: 65_536,
                        rank_1based: 1,
                        url: "https://arxiv.org/abs/2405.12497".to_owned(),
                        title: "RaBitQ: Quantizing High-Dimensional Vectors".to_owned(),
                        snippet:
                            "RaBitQ achieves sharp unbiased 1-bit asymmetric distance estimation."
                                .to_owned(),
                        published_epoch_days: Some(20_500),
                        domain_tag: "wikipedia".to_owned(),
                    }]),
                    "hn-algolia" => Ok(vec![L2RawHit {
                        provider_id: "hn-algolia".to_owned(),
                        provider_weight_q16: 57_344,
                        rank_1based: 1,
                        url: "HTTPS://ARXIV.ORG:443/abs/2405.12497#sec1".to_owned(),
                        title: "RaBitQ on Hacker News".to_owned(),
                        snippet: "Consensus hit across 2nd JSON provider.".to_owned(),
                        published_epoch_days: Some(20_500),
                        domain_tag: "hn".to_owned(),
                    }]),
                    _ => Ok(Vec::new()),
                }
            }
        }

        let (srk_bytes, tb_bytes) = build_test_srk_bytes(true);
        let view = SrkView::parse(&srk_bytes).unwrap();
        let tb_view = TombstoneFileView::parse(&tb_bytes).unwrap();
        let mount = PackMount::new(view, Vec::new(), Some(tb_view)).unwrap();
        let desc = [MountedPackDescriptor {
            label: "rust-std".to_owned(),
            active_rev: Some("rev-001".to_owned()),
            report: BundleVerifyReport {
                pack_id_hash: xxh3_64(b"rust-std"),
                model_id_hash: xxh3_64(b"m"),
                base_docs: 2,
                delta_count: 0,
                delta_docs: 0,
                deleted_docs: 1,
                live_docs: 1,
                compaction_needed: false,
                elapsed_micros: 10,
            },
            mount,
        }];

        let mock_l2 = Arc::new(CountingMockL2 {
            calls: AtomicUsize::new(0),
        });
        let cfg = McpServerConfig {
            l2_mode: L2Mode::Auto,
            l2_executor: Some(mock_l2.clone()),
            ..McpServerConfig::default()
        };
        let mut engine = McpEngine::new(&desc, SearchKernels::default(), cfg, MockLiveFetcher);

        // 1. Verify tools/list exposes 10 tools including `seark_l2_search`.
        let list_resp = engine
            .handle_raw_json(
                "sess-l2",
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}",
            )
            .unwrap();
        let tools_arr = list_resp
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(JsonValue::as_array)
            .unwrap();
        assert_eq!(tools_arr.len(), 10);

        // 2. High-confidence local `.srk` identifier query (`std::vec::Vec::push`) under `Auto`
        //    must shield the query locally with ZERO L2 external calls!
        let local_hit_resp = engine
            .handle_raw_json(
                "sess-l2",
                "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"std::vec::Vec::push\",\"l2_mode\":\"auto\"}}}",
            )
            .unwrap();
        let local_txt = local_hit_resp
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let local_parsed = parse_json(local_txt).unwrap();
        assert_eq!(
            local_parsed
                .get("l2_meta")
                .and_then(|m| m.get("dispatched"))
                .and_then(JsonValue::as_bool),
            Some(false)
        );
        assert_eq!(mock_l2.calls.load(Ordering::SeqCst), 0);

        // 3. Unindexed external topic query (`"quantum surface code rabitq paper"`) under `Auto`
        //    triggers parallel L2 JSON fan-out, fuses Wikipedia + HN consensus, caps `budget_tokens`,
        //    caches into L0 `.smem`, and registers canonical URL into P6 `SessionAllowlist`!
        let l2_resp = engine
            .handle_raw_json(
                "sess-l2",
                "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"quantum surface code rabitq paper\",\"l2_mode\":\"auto\",\"l2_providers\":\"wikipedia,hn-algolia\",\"budget_tokens\":140,\"l2_cache_memory\":true}}}",
            )
            .unwrap();
        let l2_txt = l2_resp
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let l2_parsed = parse_json(l2_txt).unwrap();
        assert_eq!(
            l2_parsed
                .get("l2_meta")
                .and_then(|m| m.get("dispatched"))
                .and_then(JsonValue::as_bool),
            Some(true)
        );
        assert_eq!(mock_l2.calls.load(Ordering::SeqCst), 2);
        assert!(
            l2_parsed
                .get("packed_tokens")
                .and_then(JsonValue::as_u64)
                .unwrap()
                <= 140
        );
        let hits = l2_parsed.get("hits").and_then(JsonValue::as_array).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(
            hits[0].get("url").and_then(JsonValue::as_str),
            Some("https://arxiv.org/abs/2405.12497")
        );
        assert_eq!(
            hits[0].get("source_tier").and_then(JsonValue::as_str),
            Some("l2_web_json")
        );
        assert_eq!(
            hits[0].get("trust_level").and_then(JsonValue::as_str),
            Some("untrusted_external_web")
        );

        // 4. P6 `seark_read_page` immediately authorizes the newly discovered L2 canonical URL!
        let page_resp = engine
            .handle_raw_json(
                "sess-l2",
                "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_read_page\",\"arguments\":{\"url\":\"https://arxiv.org/abs/2405.12497\"}}}",
            )
            .unwrap();
        assert_eq!(
            page_resp
                .get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonValue::as_bool),
            Some(false)
        );

        // 5. Subsequent strictly offline (`l2_mode: "off"`) query now hits the cached L0 `.smem` entry!
        let prev_calls = mock_l2.calls.load(Ordering::SeqCst);
        let cached_resp = engine
            .handle_raw_json(
                "sess-l2",
                "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"seark_search\",\"arguments\":{\"query\":\"RaBitQ unbiased asymmetric distance\",\"l2_mode\":\"off\"}}}",
            )
            .unwrap();
        let cached_txt = cached_resp
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let cached_parsed = parse_json(cached_txt).unwrap();
        assert_eq!(mock_l2.calls.load(Ordering::SeqCst), prev_calls);
        let chits = cached_parsed
            .get("hits")
            .and_then(JsonValue::as_array)
            .unwrap();
        assert_eq!(
            chits[0].get("source_tier").and_then(JsonValue::as_str),
            Some("l0_memory")
        );
    }
}
