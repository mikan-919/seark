// SPDX-License-Identifier: MIT OR Apache-2.0
//! P5 DNS-rebinding-resistant SSRF Grounding Fetcher (`ApprovedAddr` + `VerifiedHost`),
//! Pure-Rust `rustls` TLS transport with explicit IP/SNI separation, RFC 9309 `robots.txt`
//! / `X-Robots-Tag: noindex` compliance, and clean-room HTML anchor text extractor
//! (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use rustls_pki_types::ServerName;
use seark_core::mcp_session::{
    SessionApprovedUrl, SessionUrlError, canonicalize_http_url, is_allowed_http_port,
};
use seark_core::net_guard::{ApprovedAddr, NetGuardError, VerifiedHost, approve_all_resolved_ips};

/// Default response body ceiling (4 MiB, `docs/SPEC.md` Section 6.2).
pub const DEFAULT_MAX_FETCH_BYTES: usize = 4 * 1024 * 1024;
/// Hard response body ceiling for untrusted web page grounding (16 MiB, `docs/SPEC.md` Section 6.2).
pub const HARD_MAX_FETCH_BYTES: usize = 16 * 1024 * 1024;
/// Maximum response body size for signed, BLAKE3-pinned `.srk` registry artifacts (512 MiB).
pub const MAX_REGISTRY_ARTIFACT_BYTES: usize = 512 * 1024 * 1024;
/// Maximum HTTP redirect hops (`docs/SPEC.md` Section 6.2).
pub const MAX_REDIRECT_HOPS: usize = 5;
/// Default extracted grounding character limit (`docs/SPEC.md` Section 7).
pub const DEFAULT_MAX_CHARS: usize = 4_000;
/// Trust marker attached to all externally fetched documents (`docs/SPEC.md` Section 6.2).
pub const UNTRUSTED_EXTERNAL_TRUST_LEVEL: &str = "untrusted_external";

const USER_AGENT_TOKEN: &str = "seark";
const USER_AGENT_HEADER: &str = concat!(
    "seark/",
    env!("CARGO_PKG_VERSION"),
    " (+https://github.com/mikan-919/seark)"
);

/// Errors produced by the P5/P6 Grounding Fetcher.
#[derive(Debug)]
pub enum FetchError {
    Url(SessionUrlError),
    NetGuard(NetGuardError),
    Io(io::Error),
    Tls(String),
    TooManyRedirects(usize),
    MissingRedirectLocation,
    SchemeDowngrade { from: String, to: String },
    ResponseTooLarge { limit: usize },
    MalformedHttpResponse(&'static str),
    HttpStatus(u16),
    BlockedByRobots(String),
    BlockedByNoIndex(String),
    InvalidUtf8,
}

impl fmt::Display for FetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Url(e) => write!(f, "URL validation error: {e}"),
            Self::NetGuard(e) => write!(f, "P5 SSRF guard blocked target: {e}"),
            Self::Io(e) => write!(f, "network I/O error: {e}"),
            Self::Tls(msg) => write!(f, "TLS handshake / transport error: {msg}"),
            Self::TooManyRedirects(max) => write!(f, "exceeded maximum redirect hops ({max})"),
            Self::MissingRedirectLocation => write!(f, "HTTP redirect missing Location header"),
            Self::SchemeDowngrade { from, to } => {
                write!(
                    f,
                    "disallowed redirect scheme downgrade from {from} to {to}"
                )
            }
            Self::ResponseTooLarge { limit } => {
                write!(
                    f,
                    "HTTP response body exceeded safety ceiling ({limit} bytes)"
                )
            }
            Self::MalformedHttpResponse(msg) => write!(f, "malformed HTTP response: {msg}"),
            Self::HttpStatus(code) => write!(f, "HTTP request failed with status {code}"),
            Self::BlockedByRobots(url) => write!(f, "blocked by origin robots.txt: {url}"),
            Self::BlockedByNoIndex(url) => {
                write!(f, "blocked by X-Robots-Tag / meta noindex policy: {url}")
            }
            Self::InvalidUtf8 => write!(f, "response payload is not valid UTF-8"),
        }
    }
}

impl std::error::Error for FetchError {}

impl From<SessionUrlError> for FetchError {
    fn from(value: SessionUrlError) -> Self {
        Self::Url(value)
    }
}

impl From<NetGuardError> for FetchError {
    fn from(value: NetGuardError) -> Self {
        Self::NetGuard(value)
    }
}

impl From<io::Error> for FetchError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Decomposed canonical HTTP(S) URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub canonical: String,
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path_and_query: String,
}

/// Parses and canonicalizes an HTTP(S) URL into scheme, host, port (80 or 443), and path+query.
pub fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl, FetchError> {
    let canonical = canonicalize_http_url(raw)?;
    let (scheme, rest) = canonical
        .split_once("://")
        .ok_or(FetchError::Url(SessionUrlError::InvalidScheme))?;
    let slash_pos = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..slash_pos];
    let path_and_query = if slash_pos < rest.len() {
        &rest[slash_pos..]
    } else {
        "/"
    };

    let default_port = if scheme == "http" { 80 } else { 443 };
    let (host, port) = if authority.starts_with('[') {
        return Err(FetchError::NetGuard(NetGuardError::IpLiteralHostNotAllowed));
    } else if let Some((h, p_str)) = authority.split_once(':') {
        let p: u16 = p_str
            .parse()
            .map_err(|_| FetchError::Url(SessionUrlError::InvalidPort))?;
        if !is_allowed_http_port(p) {
            return Err(FetchError::Url(SessionUrlError::DisallowedPort(p)));
        }
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };

    let scheme_owned = scheme.to_owned();
    let path_owned = path_and_query.to_owned();

    Ok(ParsedHttpUrl {
        canonical,
        scheme: scheme_owned,
        host,
        port,
        path_and_query: path_owned,
    })
}

/// Resolves a possibly-relative HTTP `Location` header against `current`.
pub fn resolve_redirect_location(
    current: &ParsedHttpUrl,
    location: &str,
) -> Result<ParsedHttpUrl, FetchError> {
    let trimmed = location.trim();
    if trimmed.is_empty() {
        return Err(FetchError::MissingRedirectLocation);
    }
    let without_frag = trimmed
        .split_once('#')
        .map_or(trimmed, |(before, _)| before);

    let full = if without_frag.len() >= 7
        && (without_frag[..7].eq_ignore_ascii_case("http://")
            || (without_frag.len() >= 8 && without_frag[..8].eq_ignore_ascii_case("https://")))
    {
        without_frag.to_owned()
    } else if let Some(after_slashes) = without_frag.strip_prefix("//") {
        format!("{}://{}", current.scheme, after_slashes)
    } else if without_frag.starts_with('/') {
        let port_part = if (current.scheme == "http" && current.port == 80)
            || (current.scheme == "https" && current.port == 443)
        {
            String::new()
        } else {
            format!(":{}", current.port)
        };
        format!(
            "{}://{}{}{}",
            current.scheme, current.host, port_part, without_frag
        )
    } else {
        let base_path = current
            .path_and_query
            .split_once('?')
            .map_or(current.path_and_query.as_str(), |(p, _)| p);
        let dir = match base_path.rfind('/') {
            Some(idx) => &base_path[..=idx],
            None => "/",
        };
        let port_part = if (current.scheme == "http" && current.port == 80)
            || (current.scheme == "https" && current.port == 443)
        {
            String::new()
        } else {
            format!(":{}", current.port)
        };
        format!(
            "{}://{}{}{}{}",
            current.scheme, current.host, port_part, dir, without_frag
        )
    };

    let next = parse_http_url(&full)?;
    if current.scheme == "https" && next.scheme == "http" {
        return Err(FetchError::SchemeDowngrade {
            from: current.scheme.clone(),
            to: next.scheme,
        });
    }
    Ok(next)
}

/// Pluggable DNS resolver interface for P5 multi-record validation.
pub trait DnsResolver {
    fn resolve(&self, host: &VerifiedHost, port: u16) -> Result<Vec<IpAddr>, FetchError>;
}

/// Standard OS DNS resolver via `std::net::ToSocketAddrs`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StdDnsResolver;

impl DnsResolver for StdDnsResolver {
    fn resolve(&self, host: &VerifiedHost, port: u16) -> Result<Vec<IpAddr>, FetchError> {
        let addrs: Vec<IpAddr> = (host.as_str(), port)
            .to_socket_addrs()?
            .map(|sa| sa.ip())
            .collect();
        if addrs.is_empty() {
            return Err(FetchError::NetGuard(NetGuardError::EmptyResolution));
        }
        Ok(addrs)
    }
}

/// Raw HTTP response returned by an [`HttpTransport`].
#[derive(Clone, Debug)]
pub struct RawHttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl RawHttpResponse {
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Pluggable HTTP transport connecting strictly to a P5-verified [`ApprovedAddr`]
/// while presenting a [`VerifiedHost`] in HTTP `Host` / TLS SNI.
pub trait HttpTransport {
    fn get(
        &self,
        addr: ApprovedAddr,
        host: &VerifiedHost,
        scheme: &str,
        path_and_query: &str,
        max_bytes: usize,
    ) -> Result<RawHttpResponse, FetchError>;

    /// Executes an HTTP/1.1 request (`GET` or `POST`) with optional custom headers and payload
    /// strictly against a P5-verified `(ApprovedAddr, VerifiedHost)` pair.
    #[allow(clippy::too_many_arguments)]
    fn request(
        &self,
        method: &str,
        addr: ApprovedAddr,
        host: &VerifiedHost,
        scheme: &str,
        path_and_query: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&[u8]>,
        max_bytes: usize,
    ) -> Result<RawHttpResponse, FetchError> {
        if method.eq_ignore_ascii_case("GET") && extra_headers.is_empty() && body.is_none() {
            return self.get(addr, host, scheme, path_and_query, max_bytes);
        }
        let _ = (
            method,
            addr,
            host,
            scheme,
            path_and_query,
            extra_headers,
            body,
            max_bytes,
        );
        Err(FetchError::MalformedHttpResponse(
            "custom HTTP method or headers not supported by transport",
        ))
    }
}

fn shared_tls_config() -> &'static Arc<ClientConfig> {
    static TLS_CONFIG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    TLS_CONFIG.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let config = ClientConfig::builder_with_provider(Arc::new(rustls_rustcrypto::provider()))
            .with_safe_default_protocol_versions()
            .expect("Pure-Rust TLS 1.2/1.3 cipher suites valid")
            .with_root_certificates(roots)
            .with_no_client_auth();
        Arc::new(config)
    })
}

/// Pure-Rust `TcpStream` + `rustls` HTTP/1.1 transport enforcing strict
/// IP (`ApprovedAddr`) vs TLS SNI / HTTP `Host` (`VerifiedHost`) separation.
#[derive(Clone, Copy, Debug)]
pub struct StdHttpTransport {
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
}

impl Default for StdHttpTransport {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(8),
            read_timeout: Duration::from_secs(15),
        }
    }
}

impl StdHttpTransport {
    /// Returns a transport configured with extended timeouts for multi-megabyte `.srk` downloads.
    #[must_use]
    pub const fn for_registry_artifacts() -> Self {
        Self {
            connect_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(120),
        }
    }
}

impl HttpTransport for StdHttpTransport {
    fn get(
        &self,
        addr: ApprovedAddr,
        host: &VerifiedHost,
        scheme: &str,
        path_and_query: &str,
        max_bytes: usize,
    ) -> Result<RawHttpResponse, FetchError> {
        self.request(
            "GET",
            addr,
            host,
            scheme,
            path_and_query,
            &[],
            None,
            max_bytes,
        )
    }

    fn request(
        &self,
        method: &str,
        addr: ApprovedAddr,
        host: &VerifiedHost,
        scheme: &str,
        path_and_query: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&[u8]>,
        max_bytes: usize,
    ) -> Result<RawHttpResponse, FetchError> {
        if !method.eq_ignore_ascii_case("GET") && !method.eq_ignore_ascii_case("POST") {
            return Err(FetchError::MalformedHttpResponse(
                "only GET and POST methods are permitted",
            ));
        }
        for &(hk, hv) in extra_headers {
            if hk.is_empty()
                || hk.bytes().any(|b| b == b'\r' || b == b'\n' || b == b':')
                || hv.bytes().any(|b| b == b'\r' || b == b'\n')
            {
                return Err(FetchError::MalformedHttpResponse(
                    "invalid HTTP header name or CRLF injection attempt",
                ));
            }
        }

        let cap = max_bytes.min(MAX_REGISTRY_ARTIFACT_BYTES);
        let mut stream = TcpStream::connect_timeout(&addr.socket_addr(), self.connect_timeout)?;
        stream.set_read_timeout(Some(self.read_timeout))?;
        stream.set_write_timeout(Some(self.connect_timeout))?;

        let default_port = if scheme == "https" { 443 } else { 80 };
        let host_hdr = if addr.port() == default_port {
            host.as_str().to_owned()
        } else {
            format!("{}:{}", host.as_str(), addr.port())
        };

        let has_custom_accept = extra_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("accept"));
        let upper_method = if method.eq_ignore_ascii_case("POST") {
            "POST"
        } else {
            "GET"
        };

        let mut req = format!(
            "{upper_method} {path_and_query} HTTP/1.1\r\nHost: {host_hdr}\r\nUser-Agent: {USER_AGENT_HEADER}\r\n"
        );
        if !has_custom_accept {
            req.push_str("Accept: */*\r\n");
        }
        for &(hk, hv) in extra_headers {
            req.push_str(hk);
            req.push_str(": ");
            req.push_str(hv);
            req.push_str("\r\n");
        }
        if let Some(payload) = body {
            req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
        }
        req.push_str("Accept-Encoding: identity\r\nConnection: close\r\n\r\n");

        if scheme == "https" {
            let sni = ServerName::try_from(host.as_str().to_owned()).map_err(|e| {
                FetchError::Tls(format!("invalid TLS SNI '{}': {e}", host.as_str()))
            })?;
            let conn = ClientConnection::new(Arc::clone(shared_tls_config()), sni)
                .map_err(|e| FetchError::Tls(e.to_string()))?;
            let mut tls_stream = StreamOwned::new(conn, stream);
            tls_stream.write_all(req.as_bytes())?;
            if let Some(payload) = body {
                tls_stream.write_all(payload)?;
            }
            tls_stream.flush()?;
            read_raw_http_response(tls_stream, cap)
        } else {
            stream.write_all(req.as_bytes())?;
            if let Some(payload) = body {
                stream.write_all(payload)?;
            }
            stream.flush()?;
            read_raw_http_response(stream, cap)
        }
    }
}

/// Parses an HTTP/1.0 or HTTP/1.1 response stream (including `Transfer-Encoding: chunked`)
/// with bounded header and body sizes.
pub fn read_raw_http_response<R: Read>(
    stream: R,
    max_body_bytes: usize,
) -> Result<RawHttpResponse, FetchError> {
    let cap = max_body_bytes.min(MAX_REGISTRY_ARTIFACT_BYTES);
    let mut reader = BufReader::new(stream);

    let mut status_line = String::new();
    let n = read_bounded_line(&mut reader, &mut status_line, 8 * 1024)?;
    if n == 0 {
        return Err(FetchError::MalformedHttpResponse("empty status line"));
    }
    let parts: Vec<&str> = status_line.split_whitespace().collect();
    if parts.len() < 2 || !parts[0].starts_with("HTTP/1.") {
        return Err(FetchError::MalformedHttpResponse("invalid HTTP version"));
    }
    let status: u16 = parts[1]
        .parse()
        .map_err(|_| FetchError::MalformedHttpResponse("invalid status code"))?;

    let mut headers = Vec::new();
    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;

    for _ in 0..128 {
        let mut line = String::new();
        let read_n = read_bounded_line(&mut reader, &mut line, 16 * 1024)?;
        if read_n == 0 {
            return Err(FetchError::MalformedHttpResponse(
                "unexpected EOF inside headers",
            ));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            return Err(FetchError::MalformedHttpResponse("malformed header line"));
        };
        let key = k.trim().to_owned();
        let val = v.trim().to_owned();
        if key.eq_ignore_ascii_case("transfer-encoding")
            && val.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        } else if key.eq_ignore_ascii_case("content-length") {
            let len: usize = val
                .parse()
                .map_err(|_| FetchError::MalformedHttpResponse("invalid Content-Length"))?;
            if len > cap {
                return Err(FetchError::ResponseTooLarge { limit: cap });
            }
            content_length = Some(len);
        }
        headers.push((key, val));
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader, cap)?
    } else if let Some(expected) = content_length {
        let mut buf = vec![0u8; expected];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        read_to_end_capped(&mut reader, cap)?
    };

    Ok(RawHttpResponse {
        status,
        headers,
        body,
    })
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut String,
    max_line_bytes: usize,
) -> Result<usize, FetchError> {
    let mut raw = Vec::new();
    let mut total = 0usize;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            break;
        }
        if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if total + take > max_line_bytes {
                return Err(FetchError::MalformedHttpResponse("header line too long"));
            }
            raw.extend_from_slice(&buf[..take]);
            reader.consume(take);
            total += take;
            break;
        }
        let avail = buf.len();
        if total + avail > max_line_bytes {
            return Err(FetchError::MalformedHttpResponse("header line too long"));
        }
        raw.extend_from_slice(buf);
        reader.consume(avail);
        total += avail;
    }
    let s = String::from_utf8(raw).map_err(|_| FetchError::InvalidUtf8)?;
    out.push_str(&s);
    Ok(total)
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, FetchError> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = read_bounded_line(reader, &mut size_line, 1024)?;
        if n == 0 {
            return Err(FetchError::MalformedHttpResponse(
                "unexpected EOF in chunked body",
            ));
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| FetchError::MalformedHttpResponse("invalid chunk size hex"))?;
        if chunk_len == 0 {
            // Drain trailing headers until empty line.
            loop {
                let mut tr = String::new();
                let tn = read_bounded_line(reader, &mut tr, 4096)?;
                if tn == 0 || tr.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(FetchError::ResponseTooLarge { limit: max_bytes });
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..start + chunk_len])?;

        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if &crlf != b"\r\n" {
            return Err(FetchError::MalformedHttpResponse(
                "missing CRLF after chunk payload",
            ));
        }
    }
    Ok(out)
}

fn read_to_end_capped<R: Read>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, FetchError> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        if out.len() + n > max_bytes {
            return Err(FetchError::ResponseTooLarge { limit: max_bytes });
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

// ============================================================================
// RFC 9309 `robots.txt` & `X-Robots-Tag` / `<meta name="robots">` Evaluation
// ============================================================================

/// Evaluates RFC 9309 `robots.txt` `Allow` / `Disallow` rules for `user_agent_token`
/// (specific agent group overrides `*`; longest matching pattern wins; ties favor `Allow`).
#[must_use]
pub fn is_allowed_by_robots_txt(
    robots_txt: &str,
    user_agent_token: &str,
    path_and_query: &str,
) -> bool {
    #[derive(Clone, Copy)]
    struct Rule<'a> {
        allow: bool,
        pattern: &'a str,
    }

    let ua_target = user_agent_token.to_ascii_lowercase();
    let mut specific_rules: Vec<Rule<'_>> = Vec::new();
    let mut wildcard_rules: Vec<Rule<'_>> = Vec::new();

    let mut current_agents: Vec<String> = Vec::new();
    let mut saw_rule_in_group = false;

    for raw_line in robots_txt.lines() {
        let without_comment = raw_line
            .split_once('#')
            .map_or(raw_line, |(before, _)| before)
            .trim();
        if without_comment.is_empty() {
            continue;
        }
        let Some((field, val)) = without_comment.split_once(':') else {
            continue;
        };
        let key = field.trim().to_ascii_lowercase();
        let value = val.trim();

        if key == "user-agent" {
            if saw_rule_in_group {
                current_agents.clear();
                saw_rule_in_group = false;
            }
            current_agents.push(value.to_ascii_lowercase());
        } else if key == "allow" || key == "disallow" {
            saw_rule_in_group = true;
            if value.is_empty() {
                continue;
            }
            let allow = key == "allow";
            let matches_specific = current_agents
                .iter()
                .any(|a| a == &ua_target || a.starts_with(&format!("{ua_target}/")));
            let matches_wildcard = current_agents.iter().any(|a| a == "*");
            if matches_specific {
                specific_rules.push(Rule {
                    allow,
                    pattern: value,
                });
            } else if matches_wildcard {
                wildcard_rules.push(Rule {
                    allow,
                    pattern: value,
                });
            }
        }
    }

    let active = if !specific_rules.is_empty() {
        &specific_rules
    } else {
        &wildcard_rules
    };

    let mut best: Option<(usize, bool)> = None;
    for r in active {
        if robots_pattern_matches(r.pattern, path_and_query) {
            let pat_len = r.pattern.len();
            match best {
                None => best = Some((pat_len, r.allow)),
                Some((best_len, best_allow)) => {
                    if pat_len > best_len || (pat_len == best_len && r.allow && !best_allow) {
                        best = Some((pat_len, r.allow));
                    }
                }
            }
        }
    }
    best.is_none_or(|(_, allow)| allow)
}

fn robots_pattern_matches(pattern: &str, path: &str) -> bool {
    let anchored_end = pattern.ends_with('$');
    let core = if anchored_end {
        &pattern[..pattern.len() - 1]
    } else {
        pattern
    };
    let parts: Vec<&str> = core.split('*').collect();
    if parts.len() == 1 {
        return if anchored_end {
            path == core
        } else {
            path.starts_with(core)
        };
    }

    let mut pos = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            if !path.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if let Some(rel) = path[pos..].find(part) {
            pos += rel + part.len();
        } else {
            return false;
        }
    }
    if anchored_end {
        if let Some(last) = parts.last()
            && !last.is_empty()
        {
            return path.ends_with(last) && pos <= path.len();
        }
        pos == path.len()
    } else {
        true
    }
}

fn headers_have_noindex(headers: &[(String, String)]) -> bool {
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("x-robots-tag") {
            let lower = v.to_ascii_lowercase();
            if lower
                .split([',', ';', ' ', '\t'])
                .any(|tok| tok == "noindex" || tok == "none")
            {
                return true;
            }
        }
    }
    false
}

fn html_has_meta_noindex(html: &str) -> bool {
    let lower = html.to_ascii_lowercase();
    let mut offset = 0usize;
    while let Some(rel) = lower[offset..].find("<meta") {
        let start = offset + rel;
        let Some(end_rel) = lower[start..].find('>') else {
            break;
        };
        let tag = &lower[start..start + end_rel + 1];
        if (tag.contains("name=\"robots\"")
            || tag.contains("name='robots'")
            || tag.contains("name=\"seark\""))
            && (tag.contains("noindex") || tag.contains("content=\"none\""))
        {
            return true;
        }
        offset = start + end_rel + 1;
    }
    false
}

// ============================================================================
// Clean-Room HTML Grounding & Anchor Text Extractor
// ============================================================================

/// Extracts `(title, grounded_text)` from HTML or plain text, optionally slicing
/// from `anchor` (`id="<anchor>"` or `name="<anchor>"`) and truncating cleanly at
/// `max_chars` characters.
#[must_use]
pub fn extract_grounded_text(
    raw: &str,
    is_html: bool,
    anchor: Option<&str>,
    max_chars: usize,
) -> (String, String) {
    let cap_chars = if max_chars == 0 {
        DEFAULT_MAX_CHARS
    } else {
        max_chars
    };
    if !is_html {
        let title = raw
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim()
            .chars()
            .take(120)
            .collect();
        return (title, truncate_chars(raw.trim(), cap_chars));
    }

    let title = extract_html_title(raw);
    let cleaned = strip_non_content_blocks(raw);
    let slice_src = if let Some(anc) = anchor.filter(|a| !a.is_empty())
        && let Some(pos) = find_anchor_offset(&cleaned, anc)
    {
        &cleaned[pos..]
    } else {
        cleaned.as_str()
    };

    let plain = html_tags_to_text(slice_src);
    (title, truncate_chars(&plain, cap_chars))
}

fn extract_html_title(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    if let Some(open) = lower.find("<title")
        && let Some(gt_rel) = lower[open..].find('>')
    {
        let content_start = open + gt_rel + 1;
        if let Some(close_rel) = lower[content_start..].find("</title>") {
            let raw_title = &html[content_start..content_start + close_rel];
            return html_tags_to_text(raw_title);
        }
    }
    String::new()
}

fn find_anchor_offset(html: &str, anchor: &str) -> Option<usize> {
    for attr in ["id", "name"] {
        for quote in ['"', '\''] {
            let needle = format!("{attr}={quote}{anchor}{quote}");
            if let Some(pos) = html.find(&needle) {
                let tag_start = html[..pos].rfind('<').unwrap_or(pos);
                return Some(tag_start);
            }
        }
    }
    None
}

fn strip_non_content_blocks(html: &str) -> String {
    let mut current = remove_html_comments(html);
    for tag in ["script", "style", "nav", "noscript", "svg"] {
        current = remove_element_block(&current, tag);
    }
    current
}

fn remove_html_comments(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        if let Some(end_rel) = rest[start + 4..].find("-->") {
            rest = &rest[start + 4 + end_rel + 3..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn remove_element_block(html: &str, tag: &str) -> String {
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let lower = html.to_ascii_lowercase();

    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(&open_pat) {
        let start = cursor + rel;
        let after_tag = start + open_pat.len();
        let valid_boundary = lower
            .as_bytes()
            .get(after_tag)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'>' || *b == b'/');
        if !valid_boundary {
            out.push_str(&html[cursor..after_tag]);
            cursor = after_tag;
            continue;
        }
        out.push_str(&html[cursor..start]);
        if let Some(close_rel) = lower[after_tag..].find(&close_pat) {
            cursor = after_tag + close_rel + close_pat.len();
        } else {
            return out;
        }
    }
    out.push_str(&html[cursor..]);
    out
}

fn html_tags_to_text(html: &str) -> String {
    let mut raw = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            raw.push(' ');
        } else if ch == '>' {
            in_tag = false;
            raw.push(' ');
        } else if !in_tag {
            raw.push(ch);
        }
    }
    let decoded = decode_basic_entities(&raw);
    let mut normalized = String::with_capacity(decoded.len());
    let mut prev_space = true;
    for ch in decoded.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    normalized.trim().to_owned()
}

fn decode_basic_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';')
            && semi <= 12
        {
            let ent = &after[..semi];
            let decoded = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                "nbsp" => Some(' '),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(c) = decoded {
                out.push(c);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_owned(),
        None => s.to_owned(),
    }
}

// ============================================================================
// High-Level P5 + P6 Grounding Fetcher
// ============================================================================

/// Options controlling [`GroundingFetcher`] execution.
#[derive(Clone, Debug)]
pub struct FetchOptions {
    pub anchor: Option<String>,
    pub max_chars: usize,
    pub max_bytes: usize,
    pub respect_robots_txt: bool,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            anchor: None,
            max_chars: DEFAULT_MAX_CHARS,
            max_bytes: DEFAULT_MAX_FETCH_BYTES,
            respect_robots_txt: true,
        }
    }
}

/// Verified, bounded, untrusted external document returned by [`GroundingFetcher`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchedDocument {
    pub final_url: String,
    pub status: u16,
    pub content_type: String,
    pub title: String,
    pub extracted_text: String,
    pub redirect_hops: usize,
    pub trust_level: &'static str,
}

/// P5 SSRF-guarded HTTP(S) Grounding Fetcher with per-origin `robots.txt` cache.
pub struct GroundingFetcher<R = StdDnsResolver, T = StdHttpTransport> {
    resolver: R,
    transport: T,
    robots_cache: HashMap<String, Option<String>>,
}

impl Default for GroundingFetcher<StdDnsResolver, StdHttpTransport> {
    fn default() -> Self {
        Self::new(StdDnsResolver, StdHttpTransport::default())
    }
}

impl GroundingFetcher<StdDnsResolver, StdHttpTransport> {
    /// Creates a [`GroundingFetcher`] tuned for signed registry and Hugging Face `.srk` downloads.
    #[must_use]
    pub fn for_registry() -> Self {
        Self::new(StdDnsResolver, StdHttpTransport::for_registry_artifacts())
    }
}

impl<R: DnsResolver, T: HttpTransport> GroundingFetcher<R, T> {
    #[must_use]
    pub fn new(resolver: R, transport: T) -> Self {
        Self {
            resolver,
            transport,
            robots_cache: HashMap::new(),
        }
    }

    /// MCP entry point requiring a P6 [`SessionApprovedUrl`] proof witness.
    pub fn fetch_approved(
        &mut self,
        approved: &SessionApprovedUrl,
        opts: &FetchOptions,
    ) -> Result<FetchedDocument, FetchError> {
        self.fetch_url_internal(approved.as_str(), opts)
    }

    /// CLI / direct fetch entry point (`seark fetch <url>`). Still enforces full P5 SSRF,
    /// port 80/443, scheme downgrade, `robots.txt`, and `noindex` policies.
    pub fn fetch_cli_url(
        &mut self,
        raw_url: &str,
        opts: &FetchOptions,
    ) -> Result<FetchedDocument, FetchError> {
        self.fetch_url_internal(raw_url, opts)
    }

    /// Fetches raw verified bytes up to [`HARD_MAX_FETCH_BYTES`] (16 MiB).
    pub fn fetch_raw_bytes(
        &mut self,
        raw_url: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, FetchError> {
        self.fetch_registry_bytes(raw_url, max_bytes.min(HARD_MAX_FETCH_BYTES))
    }

    /// Executes a structured JSON API request (`GET` or `POST`) up to [`HARD_MAX_FETCH_BYTES`],
    /// enforcing full P5 DNS SSRF verification and HTTPS scheme-downgrade protection on every hop.
    pub fn request_json_bytes(
        &mut self,
        method: &str,
        raw_url: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&[u8]>,
        max_bytes: usize,
    ) -> Result<Vec<u8>, FetchError> {
        let cap = max_bytes.clamp(1024, HARD_MAX_FETCH_BYTES);
        let mut current = parse_http_url(raw_url)?;
        let mut cur_method = method;
        let mut cur_body = body;

        for hop in 0..=MAX_REDIRECT_HOPS {
            let vhost = VerifiedHost::try_new(&current.host)?;
            let ips = self.resolver.resolve(&vhost, current.port)?;
            let approved_addrs = approve_all_resolved_ips(&ips, current.port)?;
            let addr = approved_addrs[0];

            let resp = self.transport.request(
                cur_method,
                addr,
                &vhost,
                &current.scheme,
                &current.path_and_query,
                extra_headers,
                cur_body,
                cap,
            )?;

            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                if hop == MAX_REDIRECT_HOPS {
                    return Err(FetchError::TooManyRedirects(MAX_REDIRECT_HOPS));
                }
                let loc = resp
                    .header("location")
                    .ok_or(FetchError::MissingRedirectLocation)?;
                current = resolve_redirect_location(&current, loc)?;
                if matches!(resp.status, 301..=303) {
                    cur_method = "GET";
                    cur_body = None;
                }
                continue;
            }
            if !(200..300).contains(&resp.status) {
                return Err(FetchError::HttpStatus(resp.status));
            }
            return Ok(resp.body);
        }
        Err(FetchError::TooManyRedirects(MAX_REDIRECT_HOPS))
    }

    /// Fetches signed/BLAKE3-pinned registry artifacts up to [`MAX_REGISTRY_ARTIFACT_BYTES`] (512 MiB),
    /// enforcing full P5 DNS SSRF verification and scheme-downgrade protection on every redirect hop.
    pub fn fetch_registry_bytes(
        &mut self,
        raw_url: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, FetchError> {
        let cap = max_bytes.min(MAX_REGISTRY_ARTIFACT_BYTES);
        let mut current = parse_http_url(raw_url)?;
        for hop in 0..=MAX_REDIRECT_HOPS {
            let vhost = VerifiedHost::try_new(&current.host)?;
            let ips = self.resolver.resolve(&vhost, current.port)?;
            let approved_addrs = approve_all_resolved_ips(&ips, current.port)?;
            let addr = approved_addrs[0];

            let resp =
                self.transport
                    .get(addr, &vhost, &current.scheme, &current.path_and_query, cap)?;

            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                if hop == MAX_REDIRECT_HOPS {
                    return Err(FetchError::TooManyRedirects(MAX_REDIRECT_HOPS));
                }
                let loc = resp
                    .header("location")
                    .ok_or(FetchError::MissingRedirectLocation)?;
                current = resolve_redirect_location(&current, loc)?;
                continue;
            }
            if !(200..300).contains(&resp.status) {
                return Err(FetchError::HttpStatus(resp.status));
            }
            return Ok(resp.body);
        }
        Err(FetchError::TooManyRedirects(MAX_REDIRECT_HOPS))
    }

    fn fetch_url_internal(
        &mut self,
        raw_url: &str,
        opts: &FetchOptions,
    ) -> Result<FetchedDocument, FetchError> {
        let cap = opts.max_bytes.clamp(1024, HARD_MAX_FETCH_BYTES);
        let mut current = parse_http_url(raw_url)?;

        for hop in 0..=MAX_REDIRECT_HOPS {
            let vhost = VerifiedHost::try_new(&current.host)?;
            let ips = self.resolver.resolve(&vhost, current.port)?;
            let approved_addrs = approve_all_resolved_ips(&ips, current.port)?;
            let primary_addr = approved_addrs[0];

            if opts.respect_robots_txt {
                self.check_origin_robots(&current, primary_addr, &vhost)?;
            }

            let resp = self.transport.get(
                primary_addr,
                &vhost,
                &current.scheme,
                &current.path_and_query,
                cap,
            )?;

            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                if hop == MAX_REDIRECT_HOPS {
                    return Err(FetchError::TooManyRedirects(MAX_REDIRECT_HOPS));
                }
                let loc = resp
                    .header("location")
                    .ok_or(FetchError::MissingRedirectLocation)?;
                current = resolve_redirect_location(&current, loc)?;
                continue;
            }

            if !(200..300).contains(&resp.status) {
                return Err(FetchError::HttpStatus(resp.status));
            }

            if headers_have_noindex(&resp.headers) {
                return Err(FetchError::BlockedByNoIndex(current.canonical));
            }

            let content_type = resp
                .header("content-type")
                .unwrap_or("text/plain")
                .to_owned();
            let body_str = String::from_utf8_lossy(&resp.body);
            let ct_lower = content_type.to_ascii_lowercase();
            let is_html = ct_lower.contains("html") || body_str.contains("<html");

            if is_html && html_has_meta_noindex(&body_str) {
                return Err(FetchError::BlockedByNoIndex(current.canonical));
            }

            let (title, extracted_text) =
                extract_grounded_text(&body_str, is_html, opts.anchor.as_deref(), opts.max_chars);

            return Ok(FetchedDocument {
                final_url: current.canonical,
                status: resp.status,
                content_type,
                title,
                extracted_text,
                redirect_hops: hop,
                trust_level: UNTRUSTED_EXTERNAL_TRUST_LEVEL,
            });
        }

        Err(FetchError::TooManyRedirects(MAX_REDIRECT_HOPS))
    }

    fn check_origin_robots(
        &mut self,
        target: &ParsedHttpUrl,
        addr: ApprovedAddr,
        vhost: &VerifiedHost,
    ) -> Result<(), FetchError> {
        let origin_key = format!("{}://{}:{}", target.scheme, target.host, target.port);
        if !self.robots_cache.contains_key(&origin_key) {
            let robots_resp =
                self.transport
                    .get(addr, vhost, &target.scheme, "/robots.txt", 512 * 1024)?;
            let cached = if (200..300).contains(&robots_resp.status) {
                Some(String::from_utf8_lossy(&robots_resp.body).into_owned())
            } else if (500..600).contains(&robots_resp.status) {
                // RFC 9309: 5xx on robots.txt must be treated as full disallow.
                Some("User-agent: *\nDisallow: /\n".to_owned())
            } else {
                None
            };
            self.robots_cache.insert(origin_key.clone(), cached);
        }

        if let Some(Some(txt)) = self.robots_cache.get(&origin_key)
            && !is_allowed_by_robots_txt(txt, USER_AGENT_TOKEN, &target.path_and_query)
        {
            return Err(FetchError::BlockedByRobots(target.canonical.clone()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seark_core::mcp_session::SessionAllowlist;

    struct MockDns {
        map: HashMap<String, Vec<IpAddr>>,
    }

    impl DnsResolver for MockDns {
        fn resolve(&self, host: &VerifiedHost, _port: u16) -> Result<Vec<IpAddr>, FetchError> {
            self.map
                .get(host.as_str())
                .cloned()
                .ok_or(FetchError::NetGuard(NetGuardError::EmptyResolution))
        }
    }

    struct MockTransport {
        responses: HashMap<String, RawHttpResponse>,
    }

    impl HttpTransport for MockTransport {
        fn get(
            &self,
            _addr: ApprovedAddr,
            host: &VerifiedHost,
            scheme: &str,
            path_and_query: &str,
            max_bytes: usize,
        ) -> Result<RawHttpResponse, FetchError> {
            let key = format!("{scheme}://{}{path_and_query}", host.as_str());
            let resp = self
                .responses
                .get(&key)
                .cloned()
                .unwrap_or(RawHttpResponse {
                    status: 404,
                    headers: Vec::new(),
                    body: Vec::new(),
                });
            if resp.body.len() > max_bytes {
                return Err(FetchError::ResponseTooLarge { limit: max_bytes });
            }
            Ok(resp)
        }
    }

    #[test]
    fn p5_dns_rebinding_and_redirect_ssrf_blocked() {
        let mut dns_map = HashMap::new();
        dns_map.insert(
            "docs.example.com".to_owned(),
            vec!["1.1.1.1".parse().unwrap()],
        );
        // Rebinding host returns one public IP + one cloud-metadata link-local IP!
        dns_map.insert(
            "rebind.example.com".to_owned(),
            vec![
                "1.1.1.1".parse().unwrap(),
                "169.254.169.254".parse().unwrap(),
            ],
        );

        let mut resps = HashMap::new();
        resps.insert(
            "https://docs.example.com/Jump".to_owned(),
            RawHttpResponse {
                status: 302,
                headers: vec![(
                    "Location".to_owned(),
                    "https://rebind.example.com/secret".to_owned(),
                )],
                body: Vec::new(),
            },
        );

        let mut fetcher =
            GroundingFetcher::new(MockDns { map: dns_map }, MockTransport { responses: resps });
        let err = fetcher
            .fetch_cli_url("https://docs.example.com/Jump", &FetchOptions::default())
            .unwrap_err();
        assert!(matches!(
            err,
            FetchError::NetGuard(NetGuardError::DisallowedIp(_))
        ));
    }

    #[test]
    fn scheme_downgrade_robots_noindex_and_anchor_extraction() {
        let mut dns_map = HashMap::new();
        dns_map.insert(
            "rust.example.org".to_owned(),
            vec!["93.184.216.34".parse().unwrap()],
        );

        let mut resps = HashMap::new();
        resps.insert(
            "https://rust.example.org/robots.txt".to_owned(),
            RawHttpResponse {
                status: 200,
                headers: Vec::new(),
                body: b"User-agent: *\nDisallow: /private/\nAllow: /private/public-doc\n".to_vec(),
            },
        );
        resps.insert(
            "https://rust.example.org/private/secret".to_owned(),
            RawHttpResponse {
                status: 200,
                headers: Vec::new(),
                body: b"secret".to_vec(),
            },
        );
        resps.insert(
            "https://rust.example.org/noindex-hdr".to_owned(),
            RawHttpResponse {
                status: 200,
                headers: vec![("X-Robots-Tag".to_owned(), "noindex, follow".to_owned())],
                body: b"<html><body>hidden</body></html>".to_vec(),
            },
        );
        resps.insert(
            "https://rust.example.org/downgrade".to_owned(),
            RawHttpResponse {
                status: 301,
                headers: vec![(
                    "Location".to_owned(),
                    "http://rust.example.org/plain".to_owned(),
                )],
                body: Vec::new(),
            },
        );
        resps.insert(
            "https://rust.example.org/private/public-doc".to_owned(),
            RawHttpResponse {
                status: 200,
                headers: vec![("Content-Type".to_owned(), "text/html; charset=utf-8".to_owned())],
                body: b"<html><head><title>Vec in std::vec</title><script>evil()</script></head>\
                        <body><nav>menu</nav><p>Intro paragraph</p>\
                        <section id=\"method.push\"><h4>pub fn push(&amp;mut self, value: T)</h4>\
                        <p>Appends an element to the back of a collection.</p></section></body></html>"
                    .to_vec(),
            },
        );

        let mut fetcher =
            GroundingFetcher::new(MockDns { map: dns_map }, MockTransport { responses: resps });

        assert!(matches!(
            fetcher.fetch_cli_url(
                "https://rust.example.org/private/secret",
                &FetchOptions::default()
            ),
            Err(FetchError::BlockedByRobots(_))
        ));
        assert!(matches!(
            fetcher.fetch_cli_url(
                "https://rust.example.org/noindex-hdr",
                &FetchOptions::default()
            ),
            Err(FetchError::BlockedByNoIndex(_))
        ));
        assert!(matches!(
            fetcher.fetch_cli_url(
                "https://rust.example.org/downgrade",
                &FetchOptions::default()
            ),
            Err(FetchError::SchemeDowngrade { .. })
        ));

        let mut allowlist = SessionAllowlist::new(1, 16);
        allowlist
            .register_search_result_url("https://rust.example.org/private/public-doc")
            .unwrap();
        let witness = allowlist
            .authorize("https://rust.example.org/private/public-doc#method.push")
            .unwrap();

        let doc = fetcher
            .fetch_approved(
                &witness,
                &FetchOptions {
                    anchor: Some("method.push".to_owned()),
                    ..FetchOptions::default()
                },
            )
            .unwrap();
        assert_eq!(doc.trust_level, "untrusted_external");
        assert_eq!(doc.title, "Vec in std::vec");
        assert!(
            doc.extracted_text
                .starts_with("pub fn push(&mut self, value: T)")
        );
        assert!(!doc.extracted_text.contains("evil()"));
        assert!(!doc.extracted_text.contains("Intro paragraph"));
    }

    #[test]
    fn chunked_http_response_decoding_and_cap() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/plain\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let resp = read_raw_http_response(&raw[..], 1024).unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, b"hello world");

        let err = read_raw_http_response(&raw[..], 8).unwrap_err();
        assert!(matches!(err, FetchError::ResponseTooLarge { limit: 8 }));
    }
}
