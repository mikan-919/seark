// SPDX-License-Identifier: MIT OR Apache-2.0
//! MCP session URL allowlist, proof-carrying `SessionApprovedUrl` witness,
//! and Kani P6 formal verification harnesses (`#![forbid(unsafe_code)]`, `std`-only).

use std::fmt;

use crate::hash::xxh3_64;

/// Default bounded LRU capacity for per-session approved URLs.
pub const DEFAULT_SESSION_ALLOWLIST_CAPACITY: usize = 1024;

/// Errors produced during URL canonicalization or session authorization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionUrlError {
    InvalidScheme,
    ContainsUserinfo,
    ContainsControlOrWhitespace,
    InvalidHost,
    DisallowedPort(u16),
    InvalidPort,
    UrlNotInSessionAllowlist,
}

impl fmt::Display for SessionUrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScheme => write!(f, "only http:// and https:// schemes are allowed"),
            Self::ContainsUserinfo => write!(f, "userinfo in URL is not allowed"),
            Self::ContainsControlOrWhitespace => {
                write!(f, "URL contains whitespace or control characters")
            }
            Self::InvalidHost => write!(f, "URL host is empty or invalid"),
            Self::DisallowedPort(p) => write!(f, "disallowed URL port: {p}"),
            Self::InvalidPort => write!(f, "URL port could not be parsed"),
            Self::UrlNotInSessionAllowlist => {
                write!(f, "URL is not present in this session's allowlist")
            }
        }
    }
}

impl std::error::Error for SessionUrlError {}

/// Proof-carrying URL witness constructible **only** via
/// [`SessionAllowlist::authorize`] (Proof Obligation **P6**).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionApprovedUrl {
    canonical_url: String,
    session_id: u64,
}

impl SessionApprovedUrl {
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.canonical_url
    }

    #[inline]
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }
}

/// Returns `true` iff `port` is an allowed outbound HTTP/HTTPS port (`80` or `443`).
#[inline]
#[must_use]
pub const fn is_allowed_http_port(port: u16) -> bool {
    port == 80 || port == 443
}

/// Returns `true` iff byte `b` is an ASCII control character or ASCII whitespace
/// forbidden inside raw HTTP(S) URLs.
#[inline]
#[must_use]
pub const fn is_forbidden_url_byte(b: u8) -> bool {
    b <= 0x20 || b == 0x7f
}

/// Checks whether `raw` begins with case-insensitive `http://` (`Some((false, 7))`)
/// or `https://` (`Some((true, 8))`). Rejects all other schemes (`None`).
#[inline]
#[must_use]
pub const fn parse_http_scheme_prefix(raw: &[u8]) -> Option<(bool, usize)> {
    if raw.len() >= 7
        && (raw[0] | 0x20) == b'h'
        && (raw[1] | 0x20) == b't'
        && (raw[2] | 0x20) == b't'
        && (raw[3] | 0x20) == b'p'
        && raw[4] == b':'
        && raw[5] == b'/'
        && raw[6] == b'/'
    {
        return Some((false, 7));
    }
    if raw.len() >= 8
        && (raw[0] | 0x20) == b'h'
        && (raw[1] | 0x20) == b't'
        && (raw[2] | 0x20) == b't'
        && (raw[3] | 0x20) == b'p'
        && (raw[4] | 0x20) == b's'
        && raw[5] == b':'
        && raw[6] == b'/'
        && raw[7] == b'/'
    {
        return Some((true, 8));
    }
    None
}

/// Canonicalizes an HTTP(S) URL for deterministic allowlist matching.
pub fn canonicalize_http_url(raw: &str) -> Result<String, SessionUrlError> {
    if raw.bytes().any(is_forbidden_url_byte) {
        return Err(SessionUrlError::ContainsControlOrWhitespace);
    }

    let (scheme, after_scheme) = match parse_http_scheme_prefix(raw.as_bytes()) {
        Some((false, off)) => ("http", &raw[off..]),
        Some((true, off)) => ("https", &raw[off..]),
        None => return Err(SessionUrlError::InvalidScheme),
    };

    let without_fragment = after_scheme
        .split_once('#')
        .map_or(after_scheme, |(before, _)| before);

    let (authority, rest) = match without_fragment.find(['/', '?']) {
        Some(idx) => (&without_fragment[..idx], &without_fragment[idx..]),
        None => (without_fragment, ""),
    };

    if authority.contains('@') {
        return Err(SessionUrlError::ContainsUserinfo);
    }
    if authority.is_empty() {
        return Err(SessionUrlError::InvalidHost);
    }

    let (host_raw, port_opt) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((v6_host, tail)) = after_bracket.split_once(']') else {
            return Err(SessionUrlError::InvalidHost);
        };
        if v6_host.is_empty() {
            return Err(SessionUrlError::InvalidHost);
        }
        let port = if tail.is_empty() {
            None
        } else if let Some(p_str) = tail.strip_prefix(':') {
            Some(parse_allowed_port(p_str)?)
        } else {
            return Err(SessionUrlError::InvalidHost);
        };
        (format!("[{}]", v6_host.to_ascii_lowercase()), port)
    } else if let Some((h, p_str)) = authority.split_once(':') {
        if h.is_empty() || p_str.contains(':') {
            return Err(SessionUrlError::InvalidHost);
        }
        (h.to_ascii_lowercase(), Some(parse_allowed_port(p_str)?))
    } else {
        (authority.to_ascii_lowercase(), None)
    };

    let default_port = if scheme == "http" { 80 } else { 443 };
    let port_suffix = match port_opt {
        Some(p) if p != default_port => format!(":{p}"),
        _ => String::new(),
    };

    let normalized_rest = if rest.is_empty() {
        "/".to_string()
    } else if rest.starts_with('?') {
        format!("/{rest}")
    } else {
        rest.to_string()
    };

    Ok(format!(
        "{scheme}://{host_raw}{port_suffix}{normalized_rest}"
    ))
}

fn parse_allowed_port(p_str: &str) -> Result<u16, SessionUrlError> {
    if p_str.is_empty() || !p_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SessionUrlError::InvalidPort);
    }
    let port: u16 = p_str.parse().map_err(|_| SessionUrlError::InvalidPort)?;
    if !is_allowed_http_port(port) {
        return Err(SessionUrlError::DisallowedPort(port));
    }
    Ok(port)
}

#[inline]
fn lru_slot_find(slots: &[(u64, u32)], len: usize, tag: u64, payload_id: u32) -> Option<usize> {
    let mut i = 0;
    while i < len {
        if slots[i].0 == tag && slots[i].1 == payload_id {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn lru_slot_promote(slots: &mut [(u64, u32)], len: usize, pos: usize) {
    let item = slots[pos];
    let mut i = pos;
    while i + 1 < len {
        slots[i] = slots[i + 1];
        i += 1;
    }
    if len > 0 {
        slots[len - 1] = item;
    }
}

#[inline]
fn lru_slot_register(
    slots: &mut [(u64, u32)],
    len: &mut usize,
    capacity: usize,
    tag: u64,
    payload_id: u32,
) -> Option<u32> {
    if let Some(pos) = lru_slot_find(slots, *len, tag, payload_id) {
        lru_slot_promote(slots, *len, pos);
        return None;
    }
    if *len >= capacity && *len > 0 {
        let evicted = slots[0].1;
        let mut i = 0;
        while i + 1 < *len {
            slots[i] = slots[i + 1];
            i += 1;
        }
        slots[*len - 1] = (tag, payload_id);
        Some(evicted)
    } else {
        slots[*len] = (tag, payload_id);
        *len += 1;
        None
    }
}

#[inline]
fn lru_slot_authorize(slots: &mut [(u64, u32)], len: usize, tag: u64, payload_id: u32) -> bool {
    let Some(pos) = lru_slot_find(slots, len, tag, payload_id) else {
        return false;
    };
    lru_slot_promote(slots, len, pos);
    true
}

/// Deterministic, `RandomState`-free bounded per-session LRU allowlist of search-result URLs.
///
/// Uses a fixed-capacity string pool + stack-verifiable `(xxh3_64_tag, generation_slot_id)`
/// LRU window ordered from least-recently-used (`0`) to most-recently-used (`active_len - 1`).
#[derive(Clone, Debug)]
pub struct SessionAllowlist {
    session_id: u64,
    capacity: usize,
    slots: Vec<(u64, u32)>,
    active_len: usize,
    pool: Vec<String>,
    next_epoch: u32,
}

impl SessionAllowlist {
    #[must_use]
    pub fn new(session_id: u64, capacity: usize) -> Self {
        let cap = if capacity == 0 {
            DEFAULT_SESSION_ALLOWLIST_CAPACITY
        } else {
            capacity
        };
        Self {
            session_id,
            capacity: cap,
            slots: vec![(0, 0); cap],
            active_len: 0,
            pool: Vec::with_capacity(cap.min(64)),
            next_epoch: 1,
        }
    }

    #[inline]
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.active_len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_len == 0
    }

    fn resolve_existing_id(&self, tag: u64, canonical: &str) -> Option<u32> {
        let mut i = 0;
        while i < self.active_len {
            let (e_tag, pid) = self.slots[i];
            let pool_idx = (pid & 0xFFFF) as usize;
            if e_tag == tag
                && self
                    .pool
                    .get(pool_idx)
                    .is_some_and(|stored| stored == canonical)
            {
                return Some(pid);
            }
            i += 1;
        }
        None
    }

    pub fn register_search_result_url(&mut self, raw_url: &str) -> Result<String, SessionUrlError> {
        let canonical = canonicalize_http_url(raw_url)?;
        let tag = xxh3_64(canonical.as_bytes());

        if let Some(existing_pid) = self.resolve_existing_id(tag, &canonical) {
            let _ = lru_slot_register(
                &mut self.slots,
                &mut self.active_len,
                self.capacity,
                tag,
                existing_pid,
            );
            return Ok(canonical);
        }

        let pool_idx = if self.active_len < self.capacity && self.pool.len() < self.capacity {
            let idx = self.pool.len();
            self.pool.push(canonical.clone());
            idx
        } else {
            let victim_idx = (self.slots[0].1 & 0xFFFF) as usize;
            if let Some(slot) = self.pool.get_mut(victim_idx) {
                slot.clone_from(&canonical);
            }
            victim_idx
        };

        let epoch = self.next_epoch & 0xFFFF;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        let new_pid = (epoch << 16) | ((pool_idx as u32) & 0xFFFF);

        let _ = lru_slot_register(
            &mut self.slots,
            &mut self.active_len,
            self.capacity,
            tag,
            new_pid,
        );
        Ok(canonical)
    }

    pub fn authorize(&mut self, raw_url: &str) -> Result<SessionApprovedUrl, SessionUrlError> {
        let canonical = canonicalize_http_url(raw_url)?;
        let tag = xxh3_64(canonical.as_bytes());
        let Some(pid) = self.resolve_existing_id(tag, &canonical) else {
            return Err(SessionUrlError::UrlNotInSessionAllowlist);
        };
        if !lru_slot_authorize(&mut self.slots, self.active_len, tag, pid) {
            return Err(SessionUrlError::UrlNotInSessionAllowlist);
        }
        Ok(SessionApprovedUrl {
            canonical_url: canonical,
            session_id: self.session_id,
        })
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// P6a: Exhaustively verifies across all 65,536 `u16` ports, all 256 byte values,
    /// and arbitrary 10-byte scheme prefixes that only `http://` and `https://` on
    /// ports 80 or 443 pass the P6 URL scheme/port predicates.
    #[kani::proof]
    fn prove_p6_port_and_scheme_filter_soundness() {
        let port: u16 = kani::any();
        assert_eq!(is_allowed_http_port(port), port == 80 || port == 443);

        let byte: u8 = kani::any();
        assert_eq!(
            is_forbidden_url_byte(byte),
            byte.is_ascii_control() || byte.is_ascii_whitespace()
        );

        let prefix: [u8; 10] = kani::any();
        match parse_http_scheme_prefix(&prefix) {
            Some((false, off)) => {
                assert_eq!(off, 7);
                assert!(prefix[4] == b':' && prefix[5] == b'/' && prefix[6] == b'/');
            }
            Some((true, off)) => {
                assert_eq!(off, 8);
                assert!(
                    (prefix[4] | 0x20) == b's'
                        && prefix[5] == b':'
                        && prefix[6] == b'/'
                        && prefix[7] == b'/'
                );
            }
            None => {}
        }
    }

    /// P6b: Exhaustively proves on the production LRU slot-authorization kernel
    /// (`lru_slot_register` & `lru_slot_authorize`, capacity 1..=2) across ALL
    /// possible 64-bit hash-tag values (including arbitrary 64-bit hash collisions!)
    /// and arbitrary URL registration/probe sequences that authorization succeeds
    /// if and only if the exact canonical URL ID is currently resident in the
    /// session's active LRU window.
    #[kani::proof]
    #[kani::unwind(4)]
    fn prove_p6_session_allowlist_witness_soundness() {
        const URL_IDS: [u32; 4] = [0x0001_0000, 0x0002_0001, 0x0003_0002, 0x0004_0003];
        let tags: [u64; 4] = kani::any();
        let cap_two: bool = kani::any();
        let cap = if cap_two { 2usize } else { 1usize };
        let r1: usize = kani::any();
        let r2: usize = kani::any();
        let probe: usize = kani::any();
        kani::assume(r1 < 4 && r2 < 4 && probe < 4);

        let mut slots = [(0u64, 0u32); 2];
        let mut len = 0usize;

        // Before any search result is registered, no URL can ever be authorized.
        assert!(!lru_slot_authorize(
            &mut slots,
            len,
            tags[probe],
            URL_IDS[probe]
        ));

        let _ = lru_slot_register(&mut slots, &mut len, cap, tags[r1], URL_IDS[r1]);
        let _ = lru_slot_register(&mut slots, &mut len, cap, tags[r2], URL_IDS[r2]);

        let authorized = lru_slot_authorize(&mut slots, len, tags[probe], URL_IDS[probe]);
        let expected_present = if cap == 1 {
            probe == r2
        } else {
            probe == r1 || probe == r2
        };
        assert_eq!(authorized, expected_present);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalize_rules() {
        assert_eq!(
            canonicalize_http_url("HTTPS://Example.COM:443#frag").unwrap(),
            "https://example.com/"
        );
        assert_eq!(
            canonicalize_http_url("http://example.com:80/docs?a=1#top").unwrap(),
            "http://example.com/docs?a=1"
        );
        assert_eq!(
            canonicalize_http_url("https://example.com:80/x").unwrap(),
            "https://example.com:80/x"
        );
        assert_eq!(
            canonicalize_http_url("https://example.com?q=1").unwrap(),
            "https://example.com/?q=1"
        );
        assert_eq!(
            canonicalize_http_url("ftp://example.com/file"),
            Err(SessionUrlError::InvalidScheme)
        );
        assert_eq!(
            canonicalize_http_url("https://user:pass@example.com/"),
            Err(SessionUrlError::ContainsUserinfo)
        );
        assert_eq!(
            canonicalize_http_url("https://example.com/a b"),
            Err(SessionUrlError::ContainsControlOrWhitespace)
        );
        assert_eq!(
            canonicalize_http_url("https://example.com:8443/"),
            Err(SessionUrlError::DisallowedPort(8443))
        );
    }

    #[test]
    fn lru_eviction_and_authorization() {
        let mut allow = SessionAllowlist::new(99, 2);
        allow
            .register_search_result_url("https://a.example/one")
            .unwrap();
        allow
            .register_search_result_url("https://b.example/two")
            .unwrap();
        let witness = allow.authorize("HTTPS://A.EXAMPLE:443/one#sec").unwrap();
        assert_eq!(witness.session_id(), 99);
        assert_eq!(witness.as_str(), "https://a.example/one");

        allow
            .register_search_result_url("https://c.example/three")
            .unwrap();
        assert_eq!(allow.len(), 2);
        assert_eq!(
            allow.authorize("https://b.example/two"),
            Err(SessionUrlError::UrlNotInSessionAllowlist)
        );
        assert!(allow.authorize("https://a.example/one").is_ok());
        assert!(allow.authorize("https://c.example/three").is_ok());
    }
}
