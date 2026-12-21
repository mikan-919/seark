// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-In L2 External JSON Search API Parallel Meta-Aggregator (`#![forbid(unsafe_code)]`):
//! - Zero HTML SERP scraping, zero CAPTCHA bypass, zero User-Agent spoofing.
//! - Queries structured official JSON APIs concurrently over P5 SSRF-guarded Pure-Rust `rustls`:
//!   - Keyed general web JSON APIs: `brave`, `tavily`, `serper`, `exa`, `custom-json`
//!   - Zero-key official open-knowledge JSON APIs: `wikipedia` (auto EN/JA script routing),
//!     `crates-io`, `github-repos`, `hn-algolia`
//! - Fuses results via Kani P10-verified Q0.16 Weighted Reciprocal Rank Fusion (RRF).

use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use seark_core::json::{JsonValue, parse_json};
use seark_core::l0_memory::{L0MemoryStore, MemoryEntryInput};
use seark_core::l1_engine::{SearchResponse, SearchTimings};
use seark_core::l2_aggregator::{
    DEFAULT_L2_AUTO_MIN_SCORE_Q16, DEFAULT_L2_MAX_PER_HOST, DEFAULT_L2_RRF_K,
    DEFAULT_L2_TRUST_CAP_Q16, L2FusedHit, L2FusionConfig, L2GateOutcome, L2Mode, L2RawHit,
    L2TimeRange, evaluate_l2_gate, fuse_l2_provider_hits, l2_fused_to_search_response,
};

use crate::fetcher::{GroundingFetcher, StdDnsResolver, StdHttpTransport};

/// Default per-provider connect/read timeout in milliseconds (`3,500 ms`).
pub const DEFAULT_L2_TIMEOUT_MS: u64 = 3_500;
/// Default number of hits requested per active L2 JSON provider (`6`).
pub const DEFAULT_L2_PER_PROVIDER_LIMIT: usize = 6;
/// Maximum JSON payload size accepted from a single L2 search API response (`2 MiB`).
pub const MAX_L2_JSON_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Default TTL (`3 days`) applied when caching external L2 hits into L0 `.smem` working memory.
pub const DEFAULT_L2_MEMORY_CACHE_TTL_SECS: u32 = 3 * 86_400;

/// Trust label emitted for all hits originating from external L2 JSON search APIs.
pub const UNTRUSTED_EXTERNAL_WEB_TRUST_LEVEL: &str = "untrusted_external_web";

/// Supported structured JSON search API provider families (zero HTML scraping).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum L2ProviderKind {
    /// Brave Web Search REST JSON API (`BRAVE_SEARCH_API_KEY`).
    Brave,
    /// Tavily Search REST JSON API (`TAVILY_API_KEY`).
    Tavily,
    /// Serper Google Search REST JSON API (`SERPER_API_KEY`).
    Serper,
    /// Exa Search REST JSON API (`EXA_API_KEY`).
    Exa,
    /// User-configured generic structured JSON search endpoint (`SEARK_L2_JSON_URL`).
    CustomJson,
    /// Official MediaWiki / Wikipedia Action JSON API (zero-key, auto EN/JA script routing).
    Wikipedia,
    /// Official `crates.io` REST JSON API (zero-key).
    CratesIo,
    /// Official GitHub Repository Search REST JSON API (zero-key, optional `GITHUB_TOKEN`).
    GithubRepos,
    /// Official Hacker News Algolia REST JSON API (zero-key).
    HnAlgolia,
}

impl L2ProviderKind {
    /// Canonical provider identifier slug.
    #[inline]
    #[must_use]
    pub const fn canonical_id(self) -> &'static str {
        match self {
            Self::Brave => "brave",
            Self::Tavily => "tavily",
            Self::Serper => "serper",
            Self::Exa => "exa",
            Self::CustomJson => "custom-json",
            Self::Wikipedia => "wikipedia",
            Self::CratesIo => "crates-io",
            Self::GithubRepos => "github-repos",
            Self::HnAlgolia => "hn-algolia",
        }
    }

    /// Resolves a provider ID or alias (`"wiki"`, `"crates"`, `"github"`, `"hn"`, `"custom"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "brave" => Some(Self::Brave),
            "tavily" => Some(Self::Tavily),
            "serper" => Some(Self::Serper),
            "exa" => Some(Self::Exa),
            "custom-json" | "custom_json" | "custom" | "json-endpoint" => Some(Self::CustomJson),
            "wikipedia" | "wiki" => Some(Self::Wikipedia),
            "crates-io" | "crates_io" | "crates" | "cargo" => Some(Self::CratesIo),
            "github-repos" | "github_repos" | "github" | "gh" => Some(Self::GithubRepos),
            "hn-algolia" | "hn_algolia" | "hn" | "hackernews" => Some(Self::HnAlgolia),
            _ => None,
        }
    }
}

/// Configuration for a single external L2 JSON search provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2ProviderSpec {
    pub id: String,
    pub kind: L2ProviderKind,
    /// Base API endpoint URL (empty on `Wikipedia` means auto-select `ja`/`en` by query script).
    pub endpoint_url: String,
    pub api_key: Option<String>,
    pub weight_q16: u32,
    pub requires_api_key: bool,
    pub enabled: bool,
}

impl L2ProviderSpec {
    /// Returns `true` if this provider has all required credentials/URLs to execute queries.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        if !self.enabled {
            return false;
        }
        if self.requires_api_key && self.api_key.as_deref().is_none_or(str::is_empty) {
            return false;
        }
        if self.kind == L2ProviderKind::CustomJson && self.endpoint_url.trim().is_empty() {
            return false;
        }
        true
    }
}

/// Runtime configuration for the L2 parallel JSON meta-aggregator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2RuntimeConfig {
    pub timeout_ms: u64,
    pub per_provider_limit: usize,
    pub rrf_k: u32,
    pub auto_min_score_q16: u32,
    pub trust_cap_q16: u32,
    pub max_per_host: usize,
    pub default_filter: Option<Vec<String>>,
    pub providers: Vec<L2ProviderSpec>,
}

impl Default for L2RuntimeConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_L2_TIMEOUT_MS,
            per_provider_limit: DEFAULT_L2_PER_PROVIDER_LIMIT,
            rrf_k: DEFAULT_L2_RRF_K,
            auto_min_score_q16: DEFAULT_L2_AUTO_MIN_SCORE_Q16,
            trust_cap_q16: DEFAULT_L2_TRUST_CAP_Q16,
            max_per_host: DEFAULT_L2_MAX_PER_HOST,
            default_filter: None,
            providers: default_provider_catalog(),
        }
    }
}

fn default_provider_catalog() -> Vec<L2ProviderSpec> {
    vec![
        L2ProviderSpec {
            id: "brave".to_owned(),
            kind: L2ProviderKind::Brave,
            endpoint_url: "https://api.search.brave.com/res/v1/web/search".to_owned(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: true,
            enabled: true,
        },
        L2ProviderSpec {
            id: "tavily".to_owned(),
            kind: L2ProviderKind::Tavily,
            endpoint_url: "https://api.tavily.com/search".to_owned(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: true,
            enabled: true,
        },
        L2ProviderSpec {
            id: "serper".to_owned(),
            kind: L2ProviderKind::Serper,
            endpoint_url: "https://google.serper.dev/search".to_owned(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: true,
            enabled: true,
        },
        L2ProviderSpec {
            id: "exa".to_owned(),
            kind: L2ProviderKind::Exa,
            endpoint_url: "https://api.exa.ai/search".to_owned(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: true,
            enabled: true,
        },
        L2ProviderSpec {
            id: "custom-json".to_owned(),
            kind: L2ProviderKind::CustomJson,
            endpoint_url: String::new(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: false,
            enabled: true,
        },
        L2ProviderSpec {
            id: "wikipedia".to_owned(),
            kind: L2ProviderKind::Wikipedia,
            endpoint_url: String::new(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: false,
            enabled: true,
        },
        L2ProviderSpec {
            id: "crates-io".to_owned(),
            kind: L2ProviderKind::CratesIo,
            endpoint_url: "https://crates.io/api/v1/crates".to_owned(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: false,
            enabled: true,
        },
        L2ProviderSpec {
            id: "github-repos".to_owned(),
            kind: L2ProviderKind::GithubRepos,
            endpoint_url: "https://api.github.com/search/repositories".to_owned(),
            api_key: None,
            weight_q16: 65_536,
            requires_api_key: false,
            enabled: true,
        },
        L2ProviderSpec {
            id: "hn-algolia".to_owned(),
            kind: L2ProviderKind::HnAlgolia,
            endpoint_url: "https://hn.algolia.com/api/v1/search".to_owned(),
            api_key: None,
            weight_q16: 57_344,
            requires_api_key: false,
            enabled: true,
        },
    ]
}

/// Resolves the default `~/.config/seark/l2.toml` path on Linux, macOS, and Windows.
#[must_use]
pub fn default_l2_config_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("seark").join("l2.toml"));
    }
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        return Some(PathBuf::from(appdata).join("seark").join("l2.toml"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Some(
            PathBuf::from(home)
                .join(".config")
                .join("seark")
                .join("l2.toml"),
        );
    }
    None
}

impl L2RuntimeConfig {
    /// Loads L2 provider credentials and settings from optional `l2.toml` and environment variables.
    #[must_use]
    pub fn from_env_and_optional_toml(explicit_toml: Option<&Path>) -> Self {
        let mut cfg = Self::default();

        let toml_path = explicit_toml
            .map(Path::to_path_buf)
            .or_else(default_l2_config_path);
        if let Some(ref path) = toml_path
            && let Ok(content) = fs::read_to_string(path)
        {
            cfg.apply_toml_str(&content);
        }

        if let Ok(v) = std::env::var("BRAVE_SEARCH_API_KEY")
            && !v.trim().is_empty()
        {
            cfg.set_provider_key(L2ProviderKind::Brave, v.trim().to_owned());
        }
        if let Ok(v) = std::env::var("TAVILY_API_KEY")
            && !v.trim().is_empty()
        {
            cfg.set_provider_key(L2ProviderKind::Tavily, v.trim().to_owned());
        }
        if let Ok(v) = std::env::var("SERPER_API_KEY")
            && !v.trim().is_empty()
        {
            cfg.set_provider_key(L2ProviderKind::Serper, v.trim().to_owned());
        }
        if let Ok(v) = std::env::var("EXA_API_KEY")
            && !v.trim().is_empty()
        {
            cfg.set_provider_key(L2ProviderKind::Exa, v.trim().to_owned());
        }
        if let Ok(v) = std::env::var("GITHUB_TOKEN")
            && !v.trim().is_empty()
        {
            cfg.set_provider_key(L2ProviderKind::GithubRepos, v.trim().to_owned());
        }
        if let Ok(url) = std::env::var("SEARK_L2_JSON_URL")
            && !url.trim().is_empty()
        {
            cfg.set_custom_json_endpoint(
                url.trim().to_owned(),
                std::env::var("SEARK_L2_JSON_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().to_owned()),
            );
        }
        if let Ok(ms_raw) = std::env::var("SEARK_L2_TIMEOUT_MS")
            && let Ok(ms) = ms_raw.trim().parse::<u64>()
        {
            cfg.timeout_ms = ms.clamp(100, 30_000);
        }
        if let Ok(prov_csv) = std::env::var("SEARK_L2_PROVIDERS") {
            let parsed = parse_provider_csv(&prov_csv);
            if !parsed.is_empty() {
                cfg.default_filter = Some(parsed);
            }
        }

        cfg
    }

    /// Applies key-value lines from a clean-room `l2.toml` configuration string.
    pub fn apply_toml_str(&mut self, content: &str) {
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                continue;
            };
            let key = raw_k.trim();
            let val = strip_toml_quotes(raw_v.trim());
            match key {
                "timeout_ms" => {
                    if let Ok(ms) = val.parse::<u64>() {
                        self.timeout_ms = ms.clamp(100, 30_000);
                    }
                }
                "per_provider_limit" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.per_provider_limit = n.clamp(1, 25);
                    }
                }
                "rrf_k" => {
                    if let Ok(k) = val.parse::<u32>() {
                        self.rrf_k = k.clamp(1, 1024);
                    }
                }
                "auto_min_score_q16" => {
                    if let Ok(q) = val.parse::<u32>() {
                        self.auto_min_score_q16 = q.min(65_536);
                    }
                }
                "trust_cap_q16" => {
                    if let Ok(q) = val.parse::<u32>() {
                        self.trust_cap_q16 = q.min(65_536);
                    }
                }
                "max_per_host" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.max_per_host = n.clamp(1, 20);
                    }
                }
                "providers" => {
                    let parsed = parse_provider_csv(val);
                    if !parsed.is_empty() {
                        self.default_filter = Some(parsed);
                    }
                }
                "brave_api_key" if !val.is_empty() => {
                    self.set_provider_key(L2ProviderKind::Brave, val.to_owned());
                }
                "tavily_api_key" if !val.is_empty() => {
                    self.set_provider_key(L2ProviderKind::Tavily, val.to_owned());
                }
                "serper_api_key" if !val.is_empty() => {
                    self.set_provider_key(L2ProviderKind::Serper, val.to_owned());
                }
                "exa_api_key" if !val.is_empty() => {
                    self.set_provider_key(L2ProviderKind::Exa, val.to_owned());
                }
                "github_token" if !val.is_empty() => {
                    self.set_provider_key(L2ProviderKind::GithubRepos, val.to_owned());
                }
                "custom_json_url" if !val.is_empty() => {
                    let existing_tok = self
                        .providers
                        .iter()
                        .find(|p| p.kind == L2ProviderKind::CustomJson)
                        .and_then(|p| p.api_key.clone());
                    self.set_custom_json_endpoint(val.to_owned(), existing_tok);
                }
                "custom_json_token" if !val.is_empty() => {
                    self.set_provider_key(L2ProviderKind::CustomJson, val.to_owned());
                }
                _ => {}
            }
        }
    }

    /// Sets the API key / bearer token for a provider kind.
    pub fn set_provider_key(&mut self, kind: L2ProviderKind, key: String) {
        if let Some(p) = self.providers.iter_mut().find(|p| p.kind == kind) {
            p.api_key = Some(key);
        }
    }

    /// Sets or overrides the generic JSON endpoint URL and optional bearer token.
    pub fn set_custom_json_endpoint(&mut self, endpoint_url: String, token: Option<String>) {
        if let Some(p) = self
            .providers
            .iter_mut()
            .find(|p| p.kind == L2ProviderKind::CustomJson)
        {
            p.endpoint_url = endpoint_url;
            if token.is_some() {
                p.api_key = token;
            }
        }
    }

    /// Returns the list of ready active providers matching `override_filter` (or `self.default_filter`).
    #[must_use]
    pub fn active_providers(&self, override_filter: Option<&[String]>) -> Vec<L2ProviderSpec> {
        let effective_filter = override_filter.or(self.default_filter.as_deref());
        let want_all = effective_filter.is_some_and(|list| {
            list.iter()
                .any(|item| item.trim().eq_ignore_ascii_case("all"))
        });

        let mut out = Vec::new();
        for p in &self.providers {
            if !p.is_ready() {
                continue;
            }
            if let Some(filter) = effective_filter
                && !want_all
            {
                let matched = filter.iter().any(|tok| {
                    tok.eq_ignore_ascii_case(&p.id)
                        || L2ProviderKind::parse(tok).is_some_and(|k| k == p.kind)
                });
                if !matched {
                    continue;
                }
            }
            out.push(p.clone());
        }
        out
    }
}

/// Parses a comma-separated provider list into normalized non-empty tokens.
#[must_use]
pub fn parse_provider_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            L2ProviderKind::parse(s)
                .map_or_else(|| s.to_ascii_lowercase(), |k| k.canonical_id().to_owned())
        })
        .collect()
}

fn strip_toml_quotes(raw: &str) -> &str {
    let trimmed = raw.split('#').next().unwrap_or(raw).trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

/// Prepared HTTP request description for a structured JSON search API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedL2HttpRequest {
    pub method: &'static str,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
}

/// Returns `true` if `s` contains Japanese Hiragana, Katakana, or CJK Unified Ideographs.
#[must_use]
pub fn contains_japanese_or_cjk_script(s: &str) -> bool {
    s.chars().any(|c| {
        let u = c as u32;
        (0x3040..=0x30FF).contains(&u)
            || (0x31F0..=0x31FF).contains(&u)
            || (0x4E00..=0x9FFF).contains(&u)
            || (0xFF66..=0xFF9F).contains(&u)
    })
}

/// Percent-encodes a UTF-8 string as an RFC 3986 URL query component.
#[must_use]
pub fn urlencode_query_component(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len() + 8);
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Strips inline HTML highlight tags (e.g. `<span class="searchmatch">`) and decodes basic
/// XML/HTML entities inside structured JSON snippet fields without scraping HTML pages.
#[must_use]
pub fn clean_json_snippet_text(raw: &str) -> String {
    let mut no_tags = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            c if !in_tag => no_tags.push(c),
            _ => {}
        }
    }
    let decoded = no_tags
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Builds the structured HTTP(S) JSON request for `spec`.
pub fn build_provider_http_request(
    spec: &L2ProviderSpec,
    query: &str,
    limit: usize,
    time_range: L2TimeRange,
) -> Result<PreparedL2HttpRequest, String> {
    let trimmed_q = query.trim();
    if trimmed_q.is_empty() {
        return Err("empty search query".to_owned());
    }
    let cap_limit = limit.clamp(1, 25);
    let enc_q = urlencode_query_component(trimmed_q);

    match spec.kind {
        L2ProviderKind::Brave => {
            let key = spec
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty())
                .ok_or_else(|| "missing BRAVE_SEARCH_API_KEY".to_owned())?;
            let mut url = format!("{}?q={enc_q}&count={cap_limit}", spec.endpoint_url);
            let freshness = match time_range {
                L2TimeRange::Any => None,
                L2TimeRange::Day => Some("pd"),
                L2TimeRange::Week => Some("pw"),
                L2TimeRange::Month => Some("pm"),
                L2TimeRange::Year => Some("py"),
            };
            if let Some(f) = freshness {
                url.push_str("&freshness=");
                url.push_str(f);
            }
            Ok(PreparedL2HttpRequest {
                method: "GET",
                url,
                headers: vec![
                    ("Accept".to_owned(), "application/json".to_owned()),
                    ("X-Subscription-Token".to_owned(), key.to_owned()),
                ],
                body: None,
            })
        }
        L2ProviderKind::Tavily => {
            let key = spec
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty())
                .ok_or_else(|| "missing TAVILY_API_KEY".to_owned())?;
            let mut entries = vec![
                ("query", JsonValue::Str(trimmed_q.to_owned())),
                ("max_results", JsonValue::Uint(cap_limit as u64)),
                ("search_depth", JsonValue::Str("basic".to_owned())),
            ];
            if let Some(days) = time_range.max_age_days() {
                entries.push(("days", JsonValue::Uint(u64::from(days))));
            }
            let payload = JsonValue::obj(entries).to_json_string().into_bytes();
            Ok(PreparedL2HttpRequest {
                method: "POST",
                url: spec.endpoint_url.clone(),
                headers: vec![
                    ("Accept".to_owned(), "application/json".to_owned()),
                    ("Content-Type".to_owned(), "application/json".to_owned()),
                    ("Authorization".to_owned(), format!("Bearer {key}")),
                ],
                body: Some(payload),
            })
        }
        L2ProviderKind::Serper => {
            let key = spec
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty())
                .ok_or_else(|| "missing SERPER_API_KEY".to_owned())?;
            let mut entries = vec![
                ("q", JsonValue::Str(trimmed_q.to_owned())),
                ("num", JsonValue::Uint(cap_limit as u64)),
            ];
            let tbs = match time_range {
                L2TimeRange::Any => None,
                L2TimeRange::Day => Some("qdr:d"),
                L2TimeRange::Week => Some("qdr:w"),
                L2TimeRange::Month => Some("qdr:m"),
                L2TimeRange::Year => Some("qdr:y"),
            };
            if let Some(t) = tbs {
                entries.push(("tbs", JsonValue::Str(t.to_owned())));
            }
            let payload = JsonValue::obj(entries).to_json_string().into_bytes();
            Ok(PreparedL2HttpRequest {
                method: "POST",
                url: spec.endpoint_url.clone(),
                headers: vec![
                    ("Accept".to_owned(), "application/json".to_owned()),
                    ("Content-Type".to_owned(), "application/json".to_owned()),
                    ("X-API-KEY".to_owned(), key.to_owned()),
                ],
                body: Some(payload),
            })
        }
        L2ProviderKind::Exa => {
            let key = spec
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty())
                .ok_or_else(|| "missing EXA_API_KEY".to_owned())?;
            let payload = JsonValue::obj([
                ("query", JsonValue::Str(trimmed_q.to_owned())),
                ("numResults", JsonValue::Uint(cap_limit as u64)),
                ("type", JsonValue::Str("auto".to_owned())),
            ])
            .to_json_string()
            .into_bytes();
            Ok(PreparedL2HttpRequest {
                method: "POST",
                url: spec.endpoint_url.clone(),
                headers: vec![
                    ("Accept".to_owned(), "application/json".to_owned()),
                    ("Content-Type".to_owned(), "application/json".to_owned()),
                    ("x-api-key".to_owned(), key.to_owned()),
                ],
                body: Some(payload),
            })
        }
        L2ProviderKind::CustomJson => {
            let base = spec.endpoint_url.trim();
            if base.is_empty() {
                return Err("missing custom-json endpoint URL".to_owned());
            }
            let sep = if base.contains('?') { '&' } else { '?' };
            let mut url = format!("{base}{sep}q={enc_q}&format=json&limit={cap_limit}");
            if time_range != L2TimeRange::Any {
                url.push_str("&time_range=");
                url.push_str(time_range.as_str());
            }
            let mut headers = vec![("Accept".to_owned(), "application/json".to_owned())];
            if let Some(ref tok) = spec.api_key
                && !tok.trim().is_empty()
            {
                headers.push(("Authorization".to_owned(), format!("Bearer {}", tok.trim())));
            }
            Ok(PreparedL2HttpRequest {
                method: "GET",
                url,
                headers,
                body: None,
            })
        }
        L2ProviderKind::Wikipedia => {
            let base = if !spec.endpoint_url.trim().is_empty() {
                spec.endpoint_url.trim()
            } else if contains_japanese_or_cjk_script(trimmed_q) {
                "https://ja.wikipedia.org/w/api.php"
            } else {
                "https://en.wikipedia.org/w/api.php"
            };
            let url = format!(
                "{base}?action=query&list=search&srsearch={enc_q}&srlimit={cap_limit}&format=json&utf8=1"
            );
            Ok(PreparedL2HttpRequest {
                method: "GET",
                url,
                headers: vec![("Accept".to_owned(), "application/json".to_owned())],
                body: None,
            })
        }
        L2ProviderKind::CratesIo => {
            let url = format!("{}?q={enc_q}&per_page={cap_limit}", spec.endpoint_url);
            Ok(PreparedL2HttpRequest {
                method: "GET",
                url,
                headers: vec![("Accept".to_owned(), "application/json".to_owned())],
                body: None,
            })
        }
        L2ProviderKind::GithubRepos => {
            let url = format!("{}?q={enc_q}&per_page={cap_limit}", spec.endpoint_url);
            let mut headers = vec![(
                "Accept".to_owned(),
                "application/vnd.github+json".to_owned(),
            )];
            if let Some(ref tok) = spec.api_key
                && !tok.trim().is_empty()
            {
                headers.push(("Authorization".to_owned(), format!("Bearer {}", tok.trim())));
            }
            Ok(PreparedL2HttpRequest {
                method: "GET",
                url,
                headers,
                body: None,
            })
        }
        L2ProviderKind::HnAlgolia => {
            let url = format!(
                "{}?query={enc_q}&hitsPerPage={cap_limit}",
                spec.endpoint_url
            );
            Ok(PreparedL2HttpRequest {
                method: "GET",
                url,
                headers: vec![("Accept".to_owned(), "application/json".to_owned())],
                body: None,
            })
        }
    }
}

/// Parses a structured JSON response payload from `spec` into raw rank-ordered [`L2RawHit`]s.
pub fn parse_provider_json_response(
    spec: &L2ProviderSpec,
    query: &str,
    json_bytes: &[u8],
) -> Result<Vec<L2RawHit>, String> {
    let text = std::str::from_utf8(json_bytes)
        .map_err(|_| format!("provider '{}' returned non-UTF-8 payload", spec.id))?;
    let root = parse_json(text).map_err(|e| format!("provider '{}' invalid JSON: {e}", spec.id))?;

    let mut out = Vec::new();
    match spec.kind {
        L2ProviderKind::Brave => {
            let arr = root
                .get("web")
                .and_then(|w| w.get("results"))
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(url) = item.get("url").and_then(JsonValue::as_str) else {
                    continue;
                };
                let title = item.get("title").and_then(JsonValue::as_str).unwrap_or(url);
                let desc = item
                    .get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url: url.to_owned(),
                    title: clean_json_snippet_text(title),
                    snippet: clean_json_snippet_text(desc),
                    published_epoch_days: None,
                    domain_tag: "l2-web".to_owned(),
                });
            }
        }
        L2ProviderKind::Tavily => {
            let arr = root
                .get("results")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(url) = item.get("url").and_then(JsonValue::as_str) else {
                    continue;
                };
                let title = item.get("title").and_then(JsonValue::as_str).unwrap_or(url);
                let content = item
                    .get("content")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url: url.to_owned(),
                    title: clean_json_snippet_text(title),
                    snippet: clean_json_snippet_text(content),
                    published_epoch_days: None,
                    domain_tag: "l2-web".to_owned(),
                });
            }
        }
        L2ProviderKind::Serper => {
            let arr = root
                .get("organic")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(url) = item
                    .get("link")
                    .or_else(|| item.get("url"))
                    .and_then(JsonValue::as_str)
                else {
                    continue;
                };
                let title = item.get("title").and_then(JsonValue::as_str).unwrap_or(url);
                let snippet = item
                    .get("snippet")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url: url.to_owned(),
                    title: clean_json_snippet_text(title),
                    snippet: clean_json_snippet_text(snippet),
                    published_epoch_days: None,
                    domain_tag: "l2-web".to_owned(),
                });
            }
        }
        L2ProviderKind::Exa => {
            let arr = root
                .get("results")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(url) = item.get("url").and_then(JsonValue::as_str) else {
                    continue;
                };
                let title = item.get("title").and_then(JsonValue::as_str).unwrap_or(url);
                let snippet = item
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .map(ToOwned::to_owned)
                    .or_else(|| {
                        item.get("highlights")
                            .and_then(JsonValue::as_array)
                            .map(|hl| {
                                hl.iter()
                                    .filter_map(JsonValue::as_str)
                                    .collect::<Vec<_>>()
                                    .join(" ... ")
                            })
                    })
                    .unwrap_or_default();
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url: url.to_owned(),
                    title: clean_json_snippet_text(title),
                    snippet: clean_json_snippet_text(&snippet),
                    published_epoch_days: None,
                    domain_tag: "l2-web".to_owned(),
                });
            }
        }
        L2ProviderKind::CustomJson => {
            let arr = root
                .get("results")
                .and_then(JsonValue::as_array)
                .or_else(|| root.get("items").and_then(JsonValue::as_array))
                .or_else(|| root.get("hits").and_then(JsonValue::as_array))
                .or_else(|| root.get("organic").and_then(JsonValue::as_array))
                .or_else(|| {
                    root.get("web")
                        .and_then(|w| w.get("results"))
                        .and_then(JsonValue::as_array)
                })
                .or_else(|| root.as_array())
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(url) = item
                    .get("url")
                    .or_else(|| item.get("link"))
                    .and_then(JsonValue::as_str)
                else {
                    continue;
                };
                let title = item
                    .get("title")
                    .or_else(|| item.get("name"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or(url);
                let snippet = item
                    .get("content")
                    .or_else(|| item.get("snippet"))
                    .or_else(|| item.get("description"))
                    .or_else(|| item.get("body"))
                    .or_else(|| item.get("summary"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url: url.to_owned(),
                    title: clean_json_snippet_text(title),
                    snippet: clean_json_snippet_text(snippet),
                    published_epoch_days: None,
                    domain_tag: "l2-json".to_owned(),
                });
            }
        }
        L2ProviderKind::Wikipedia => {
            let is_ja = (!spec.endpoint_url.trim().is_empty()
                && spec.endpoint_url.contains("ja.wikipedia.org"))
                || (spec.endpoint_url.trim().is_empty() && contains_japanese_or_cjk_script(query));
            let wiki_host = if is_ja {
                "https://ja.wikipedia.org"
            } else {
                "https://en.wikipedia.org"
            };
            let arr = root
                .get("query")
                .and_then(|q| q.get("search"))
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(title) = item.get("title").and_then(JsonValue::as_str) else {
                    continue;
                };
                let slug = urlencode_query_component(&title.replace(' ', "_"));
                let url = format!("{wiki_host}/wiki/{slug}");
                let snippet = item
                    .get("snippet")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url,
                    title: format!("{title} — Wikipedia"),
                    snippet: clean_json_snippet_text(snippet),
                    published_epoch_days: None,
                    domain_tag: "wikipedia".to_owned(),
                });
            }
        }
        L2ProviderKind::CratesIo => {
            let arr = root
                .get("crates")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(name) = item.get("name").and_then(JsonValue::as_str) else {
                    continue;
                };
                let ver = item
                    .get("max_version")
                    .or_else(|| item.get("newest_version"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let desc = item
                    .get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let docs = item
                    .get("documentation")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let repo = item
                    .get("repository")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .trim()
                    .trim_end_matches(".git")
                    .trim_end_matches('/');
                let url = format!(
                    "https://crates.io/crates/{}",
                    urlencode_query_component(name)
                );
                let title = if ver.is_empty() {
                    format!("{name} — crates.io")
                } else {
                    format!("{name} v{ver} — crates.io")
                };
                let snippet = if docs.is_empty() {
                    clean_json_snippet_text(desc)
                } else {
                    format!("{} [docs: {docs}]", clean_json_snippet_text(desc))
                };
                let rank_1 = (idx + 1) as u32;
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: rank_1,
                    url,
                    title,
                    snippet: snippet.clone(),
                    published_epoch_days: None,
                    domain_tag: "crates-io".to_owned(),
                });
                if (repo.starts_with("https://") || repo.starts_with("http://"))
                    && !repo.starts_with("https://crates.io/")
                {
                    out.push(L2RawHit {
                        provider_id: spec.id.clone(),
                        provider_weight_q16: spec.weight_q16,
                        rank_1based: rank_1.saturating_mul(2),
                        url: repo.to_owned(),
                        title: format!("{name} repository"),
                        snippet,
                        published_epoch_days: None,
                        domain_tag: "crates-io".to_owned(),
                    });
                }
            }
        }
        L2ProviderKind::GithubRepos => {
            let arr = root
                .get("items")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let Some(url) = item.get("html_url").and_then(JsonValue::as_str) else {
                    continue;
                };
                let full_name = item
                    .get("full_name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(url);
                let desc = item
                    .get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let stars = item
                    .get("stargazers_count")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0);
                let lang = item
                    .get("language")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("unknown");
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url: url.to_owned(),
                    title: format!("{full_name} ({lang}, ★{stars}) — GitHub"),
                    snippet: clean_json_snippet_text(desc),
                    published_epoch_days: None,
                    domain_tag: "github".to_owned(),
                });
            }
        }
        L2ProviderKind::HnAlgolia => {
            let arr = root
                .get("hits")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            for (idx, item) in arr.iter().enumerate() {
                let obj_id = item
                    .get("objectID")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let url = item
                    .get("url")
                    .and_then(JsonValue::as_str)
                    .filter(|u| !u.trim().is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        format!(
                            "https://news.ycombinator.com/item?id={}",
                            urlencode_query_component(obj_id)
                        )
                    });
                let clean_title = {
                    let raw_title = item
                        .get("title")
                        .or_else(|| item.get("story_title"))
                        .and_then(JsonValue::as_str)
                        .filter(|t| !t.trim().is_empty())
                        .unwrap_or(url.as_str());
                    clean_json_snippet_text(raw_title)
                };
                let points = item.get("points").and_then(JsonValue::as_u64).unwrap_or(0);
                let comments = item
                    .get("num_comments")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0);
                let text_body = item
                    .get("story_text")
                    .or_else(|| item.get("comment_text"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let cleaned = clean_json_snippet_text(text_body);
                let snippet = if cleaned.is_empty() {
                    format!(
                        "Hacker News discussion ({points} points, {comments} comments, item {obj_id})"
                    )
                } else {
                    format!("[{points} pts, {comments} comments] {cleaned}")
                };
                out.push(L2RawHit {
                    provider_id: spec.id.clone(),
                    provider_weight_q16: spec.weight_q16,
                    rank_1based: (idx + 1) as u32,
                    url,
                    title: clean_title,
                    snippet,
                    published_epoch_days: None,
                    domain_tag: "hn".to_owned(),
                });
            }
        }
    }

    Ok(out)
}

/// Pluggable execution backend for L2 JSON search providers (`Send + Sync` for `std::thread::scope`).
pub trait L2JsonExecutor: Send + Sync {
    fn execute_provider(
        &self,
        spec: &L2ProviderSpec,
        query: &str,
        limit: usize,
        time_range: L2TimeRange,
        timeout_ms: u64,
    ) -> Result<Vec<L2RawHit>, String>;
}

/// Production Pure-Rust `rustls` + P5 `ApprovedAddr`/`VerifiedHost` JSON provider executor.
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveL2JsonExecutor;

impl L2JsonExecutor for LiveL2JsonExecutor {
    fn execute_provider(
        &self,
        spec: &L2ProviderSpec,
        query: &str,
        limit: usize,
        time_range: L2TimeRange,
        timeout_ms: u64,
    ) -> Result<Vec<L2RawHit>, String> {
        let req = build_provider_http_request(spec, query, limit, time_range)?;
        let timeout = Duration::from_millis(timeout_ms.clamp(100, 30_000));
        let transport = StdHttpTransport {
            connect_timeout: timeout,
            read_timeout: timeout,
        };
        let mut fetcher = GroundingFetcher::new(StdDnsResolver, transport);
        let hdr_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let bytes = fetcher
            .request_json_bytes(
                req.method,
                &req.url,
                &hdr_refs,
                req.body.as_deref(),
                MAX_L2_JSON_RESPONSE_BYTES,
            )
            .map_err(|e| format!("{}: {e}", spec.id))?;
        parse_provider_json_response(spec, query, &bytes)
    }
}

/// Per-provider execution telemetry collected during parallel L2 fan-out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2ProviderDiagnostic {
    pub provider_id: String,
    pub elapsed_us: u64,
    pub hit_count: usize,
    pub error: Option<String>,
}

/// Complete report returned by [`execute_l2_meta_search`].
#[derive(Clone, Debug)]
pub struct L2AggregationReport {
    pub mode: L2Mode,
    pub gate: L2GateOutcome,
    pub dispatched: bool,
    pub total_elapsed_us: u64,
    pub providers_queried: usize,
    pub providers_succeeded: usize,
    pub raw_hit_count: usize,
    pub fused_hits: Vec<L2FusedHit>,
    pub diagnostics: Vec<L2ProviderDiagnostic>,
    pub response: SearchResponse,
}

/// Evaluates the Kani P10a L2 dispatch gate and, if triggered, queries all selected active
/// JSON providers concurrently via `std::thread::scope` and fuses them via Kani P10b RRF.
#[allow(clippy::too_many_arguments)]
pub fn execute_l2_meta_search(
    executor: &dyn L2JsonExecutor,
    cfg: &L2RuntimeConfig,
    mode: L2Mode,
    provider_filter: Option<&[String]>,
    query: &str,
    top_k: usize,
    time_range: L2TimeRange,
    now_epoch_days: u16,
    local_resp: &SearchResponse,
) -> L2AggregationReport {
    let active = cfg.active_providers(provider_filter);
    let gate = evaluate_l2_gate(
        mode,
        active.len(),
        local_resp,
        cfg.auto_min_score_q16,
        time_range,
        now_epoch_days,
    );

    if !gate.should_dispatch {
        return L2AggregationReport {
            mode,
            gate,
            dispatched: false,
            total_elapsed_us: 0,
            providers_queried: 0,
            providers_succeeded: 0,
            raw_hit_count: 0,
            fused_hits: Vec::new(),
            diagnostics: Vec::new(),
            response: SearchResponse {
                hits: Vec::new(),
                live_candidate_count: 0,
                has_identifiers: local_resp.has_identifiers,
                should_fallback_to_l2: false,
                timings: SearchTimings::default(),
            },
        };
    }

    let t0 = Instant::now();
    let per_limit = cfg.per_provider_limit.max(top_k.min(15)).clamp(1, 25);
    let timeout_ms = cfg.timeout_ms;

    let provider_outcomes: Vec<(L2ProviderDiagnostic, Vec<L2RawHit>)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(active.len());
        for spec in &active {
            handles.push(scope.spawn(move || {
                let p_start = Instant::now();
                match executor.execute_provider(spec, query, per_limit, time_range, timeout_ms) {
                    Ok(hits) => {
                        let diag = L2ProviderDiagnostic {
                            provider_id: spec.id.clone(),
                            elapsed_us: p_start.elapsed().as_micros() as u64,
                            hit_count: hits.len(),
                            error: None,
                        };
                        (diag, hits)
                    }
                    Err(err) => {
                        let diag = L2ProviderDiagnostic {
                            provider_id: spec.id.clone(),
                            elapsed_us: p_start.elapsed().as_micros() as u64,
                            hit_count: 0,
                            error: Some(err),
                        };
                        (diag, Vec::new())
                    }
                }
            }));
        }

        let mut collected = Vec::with_capacity(handles.len());
        for (idx, h) in handles.into_iter().enumerate() {
            match h.join() {
                Ok(pair) => collected.push(pair),
                Err(_) => collected.push((
                    L2ProviderDiagnostic {
                        provider_id: active[idx].id.clone(),
                        elapsed_us: 0,
                        hit_count: 0,
                        error: Some("provider worker thread panicked".to_owned()),
                    },
                    Vec::new(),
                )),
            }
        }
        collected
    });

    let mut diagnostics = Vec::with_capacity(provider_outcomes.len());
    let mut all_raw_hits = Vec::new();
    let mut providers_succeeded = 0usize;

    for (diag, hits) in provider_outcomes {
        if diag.error.is_none() {
            providers_succeeded += 1;
        }
        diagnostics.push(diag);
        all_raw_hits.extend(hits);
    }

    let raw_hit_count = all_raw_hits.len();
    let fused_hits = fuse_l2_provider_hits(
        &all_raw_hits,
        &L2FusionConfig {
            rrf_k: cfg.rrf_k,
            trust_cap_q16: cfg.trust_cap_q16,
            top_k: top_k.max(1),
            max_per_host: cfg.max_per_host,
            now_epoch_days,
        },
    );
    let total_elapsed_us = t0.elapsed().as_micros() as u64;
    let response =
        l2_fused_to_search_response(&fused_hits, total_elapsed_us, local_resp.has_identifiers);

    L2AggregationReport {
        mode,
        gate,
        dispatched: true,
        total_elapsed_us,
        providers_queried: active.len(),
        providers_succeeded,
        raw_hit_count,
        fused_hits,
        diagnostics,
        response,
    }
}

/// Caches non-empty fused L2 findings into an [`L0MemoryStore`] as unpinned TTL-governed entries.
pub fn cache_l2_hits_into_l0_memory(
    l0_store: &mut L0MemoryStore,
    fused_hits: &[L2FusedHit],
    now_secs: u64,
    max_items: usize,
) -> usize {
    let mut saved = 0usize;
    for fh in fused_hits.iter().take(max_items) {
        if fh.snippet.trim().is_empty() {
            continue;
        }
        let body = format!(
            "{} [L2 consensus: {} (best rank #{})]",
            fh.snippet,
            fh.providers.join("+"),
            fh.best_rank_1based
        );
        let _outcome = l0_store.upsert(
            MemoryEntryInput {
                key: fh.canonical_url.clone(),
                anchor: String::new(),
                title: fh.title.clone(),
                body,
                scope_tag: fh.scope_tag.clone(),
                doc_type: "l2_cached_web".to_owned(),
                ttl_secs: Some(DEFAULT_L2_MEMORY_CACHE_TTL_SECS),
                pinned: false,
            },
            now_secs,
        );
        saved += 1;
    }
    saved
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MockJsonExecutor {
        payloads: HashMap<String, Result<Vec<u8>, String>>,
    }

    impl L2JsonExecutor for MockJsonExecutor {
        fn execute_provider(
            &self,
            spec: &L2ProviderSpec,
            query: &str,
            limit: usize,
            time_range: L2TimeRange,
            _timeout_ms: u64,
        ) -> Result<Vec<L2RawHit>, String> {
            let _req = build_provider_http_request(spec, query, limit, time_range)?;
            match self.payloads.get(&spec.id) {
                Some(Ok(bytes)) => parse_provider_json_response(spec, query, bytes),
                Some(Err(e)) => Err(e.clone()),
                None => Err("unconfigured mock provider".to_owned()),
            }
        }
    }

    #[test]
    fn parses_all_official_json_schemas_and_executes_parallel_fault_tolerant_rrf() {
        let mut cfg = L2RuntimeConfig::default();
        cfg.apply_toml_str(
            r#"
            timeout_ms = 2500
            brave_api_key = "brv-test-key"
            tavily_api_key = "tvly-test-key"
            custom_json_url = "https://search.example.org/api"
            "#,
        );

        let mut payloads = HashMap::new();
        payloads.insert(
            "brave".to_owned(),
            Ok(br#"{"web":{"results":[
                {"title":"Rust Vec::retain Guide","url":"https://doc.rust-lang.org/std/vec/struct.Vec.html","description":"Retains only the elements specified by the predicate."},
                {"title":"RaBitQ Quantization","url":"https://arxiv.org/abs/2405.12497","description":"1-bit vector quantization with theoretical error bounds."}
            ]}}"#
                .to_vec()),
        );
        payloads.insert(
            "tavily".to_owned(),
            Ok(br#"{"results":[
                {"title":"RaBitQ Paper","url":"HTTPS://ARXIV.ORG:443/abs/2405.12497#abstract","content":"Asymmetric 1-bit quantization for high-dimensional ANN."}
            ]}"#
                .to_vec()),
        );
        payloads.insert(
            "wikipedia".to_owned(),
            Ok(
                r#"{"query":{"search":[
                {"title":"量子コンピュータ","snippet":"<span class=\"searchmatch\">量子</span>ビットを用いた計算機 &amp; 誤り訂正。"}
            ]}}"#
                .as_bytes()
                .to_vec(),
            ),
        );
        payloads.insert(
            "crates-io".to_owned(),
            Ok(br#"{"crates":[
                {"name":"seark","max_version":"0.5.0","description":"Clean-room local-first hybrid search","documentation":"https://docs.rs/seark"}
            ]}"#
                .to_vec()),
        );
        payloads.insert(
            "hn-algolia".to_owned(),
            Ok(br#"{"hits":[
                {"objectID":"424242","title":"Show HN: RaBitQ","url":"https://arxiv.org/abs/2405.12497","points":280,"num_comments":64}
            ]}"#
                .to_vec()),
        );
        payloads.insert(
            "github-repos".to_owned(),
            Err("simulated HTTP 503 timeout".to_owned()),
        );
        payloads.insert(
            "custom-json".to_owned(),
            Ok(br#"{"results":[
                {"title":"RaBitQ Mirror","url":"https://arxiv.org/abs/2405.12497","content":"Consensus from 4th JSON source."}
            ]}"#
                .to_vec()),
        );

        let exec = MockJsonExecutor { payloads };
        let empty_local = SearchResponse {
            hits: Vec::new(),
            live_candidate_count: 0,
            has_identifiers: false,
            should_fallback_to_l2: true,
            timings: SearchTimings::default(),
        };

        let off_rep = execute_l2_meta_search(
            &exec,
            &cfg,
            L2Mode::Off,
            None,
            "量子コンピュータ RaBitQ",
            5,
            L2TimeRange::Any,
            20_500,
            &empty_local,
        );
        assert!(!off_rep.dispatched);
        assert_eq!(off_rep.providers_queried, 0);

        let rep = execute_l2_meta_search(
            &exec,
            &cfg,
            L2Mode::Auto,
            None,
            "量子コンピュータ RaBitQ",
            10,
            L2TimeRange::Week,
            20_500,
            &empty_local,
        );
        assert!(rep.dispatched);
        assert_eq!(rep.providers_queried, 7);
        assert_eq!(rep.providers_succeeded, 6);
        assert!(!rep.fused_hits.is_empty());
        assert_eq!(
            rep.fused_hits[0].canonical_url,
            "https://arxiv.org/abs/2405.12497"
        );
        assert_eq!(rep.fused_hits[0].provider_count, 4);

        let ja_wiki = rep
            .fused_hits
            .iter()
            .find(|h| {
                h.canonical_url
                    .starts_with("https://ja.wikipedia.org/wiki/")
            })
            .expect("Japanese query routed to ja.wikipedia.org");
        assert!(
            ja_wiki
                .snippet
                .contains("量子ビットを用いた計算機 & 誤り訂正。")
        );
        assert!(!ja_wiki.snippet.contains("<span"));

        let mut l0 = L0MemoryStore::new("l2-cache-test");
        let cached = cache_l2_hits_into_l0_memory(&mut l0, &rep.fused_hits, 1_700_000_000, 3);
        assert_eq!(cached, 3);
        assert_eq!(l0.stats(1_700_000_000).live_entries, 3);
    }
}
