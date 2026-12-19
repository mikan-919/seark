// SPDX-License-Identifier: MIT OR Apache-2.0
//! MCP session URL allowlist and proof-carrying `SessionApprovedUrl` witness.

use std::collections::{HashSet, VecDeque};
use std::fmt;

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
/// `SessionAllowlist::authorize`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionApprovedUrl {
    canonical_url: String,
    session_id: u64,
}

impl SessionApprovedUrl {
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.canonical_url
    }

    #[inline]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }
}

/// Canonicalizes an HTTP(S) URL for deterministic allowlist matching.
pub fn canonicalize_http_url(raw: &str) -> Result<String, SessionUrlError> {
    if raw
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(SessionUrlError::ContainsControlOrWhitespace);
    }

    let (scheme, after_scheme) = if raw.len() >= 7 && raw[..7].eq_ignore_ascii_case("http://") {
        ("http", &raw[7..])
    } else if raw.len() >= 8 && raw[..8].eq_ignore_ascii_case("https://") {
        ("https", &raw[8..])
    } else {
        return Err(SessionUrlError::InvalidScheme);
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
    if port != 80 && port != 443 {
        return Err(SessionUrlError::DisallowedPort(port));
    }
    Ok(port)
}

/// Bounded per-session LRU allowlist of search-result URLs.
#[derive(Clone, Debug)]
pub struct SessionAllowlist {
    session_id: u64,
    capacity: usize,
    order: VecDeque<String>,
    set: HashSet<String>,
}

impl SessionAllowlist {
    pub fn new(session_id: u64, capacity: usize) -> Self {
        let cap = if capacity == 0 {
            DEFAULT_SESSION_ALLOWLIST_CAPACITY
        } else {
            capacity
        };
        Self {
            session_id,
            capacity: cap,
            order: VecDeque::with_capacity(cap.min(64)),
            set: HashSet::with_capacity(cap.min(64)),
        }
    }

    #[inline]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.set.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    pub fn register_search_result_url(&mut self, raw_url: &str) -> Result<String, SessionUrlError> {
        let canonical = canonicalize_http_url(raw_url)?;
        if self.set.contains(&canonical) {
            self.promote(&canonical);
            return Ok(canonical);
        }
        while self.set.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.set.remove(&evicted);
            } else {
                break;
            }
        }
        self.set.insert(canonical.clone());
        self.order.push_back(canonical.clone());
        Ok(canonical)
    }

    pub fn authorize(&mut self, raw_url: &str) -> Result<SessionApprovedUrl, SessionUrlError> {
        let canonical = canonicalize_http_url(raw_url)?;
        if !self.set.contains(&canonical) {
            return Err(SessionUrlError::UrlNotInSessionAllowlist);
        }
        self.promote(&canonical);
        Ok(SessionApprovedUrl {
            canonical_url: canonical,
            session_id: self.session_id,
        })
    }

    fn promote(&mut self, canonical: &str) {
        if let Some(pos) = self.order.iter().position(|u| u == canonical)
            && let Some(item) = self.order.remove(pos)
        {
            self.order.push_back(item);
        }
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
